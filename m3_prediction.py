"""
M3: 预测模型 - 基于神经网络和随机森林的区域出行需求量预测
目标：预测热门区域（PULocationID）在未来某个小时的需求量（订单数）
使用时间序列特征 + 滞后特征
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
from datetime import datetime

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)

# ----------------------------- 1. 辅助函数 -----------------------------
def get_top_zone(df, top_n=1):
    """
    返回上客量最高的区域 ID（PULocationID）
    参数:
        df: 清洗后的完整数据
        top_n: 返回前 top_n 个区域，默认 1
    """
    if 'PULocationID' not in df.columns:
        raise KeyError("数据中缺少 PULocationID 列，无法进行区域分析。请确保清洗后的数据包含该字段。")
    zone_counts = df['PULocationID'].value_counts()
    top_zone = zone_counts.index[0] if top_n == 1 else zone_counts.index[:top_n]
    return top_zone


def prepare_hourly_demand(df, target_zone):
    """
    为指定区域按小时聚合订单量，并构造时间特征
    返回 DataFrame，包含以下列：
        - hour_bucket: 时间桶（datetime）
        - demand: 该小时内的订单数
        - hour: 小时（0-23）
        - dayofweek: 星期几（0=周一）
        - is_weekend: 是否周末
        - is_peak: 是否高峰时段（工作日早晚高峰）
        - is_holiday: 是否节假日（仅元旦）
    """
    # 筛选该区域的行程
    df_zone = df[df['PULocationID'] == target_zone].copy()
    if len(df_zone) == 0:
        raise ValueError(f"区域 {target_zone} 没有任何行程记录，请检查区域ID是否正确。")

    # 按小时聚合
    df_zone['hour_bucket'] = df_zone['tpep_pickup_datetime'].dt.floor('H')
    hourly = df_zone.groupby('hour_bucket').size().reset_index(name='demand')

    # 时间特征
    hourly['hour'] = hourly['hour_bucket'].dt.hour
    hourly['dayofweek'] = hourly['hour_bucket'].dt.dayofweek          # 0=Monday
    hourly['is_weekend'] = (hourly['dayofweek'] >= 5).astype(int)
    # 高峰时段：工作日 7-9 点 或 17-19 点
    hourly['is_peak'] = (
        (hourly['hour'].between(7, 9) | hourly['hour'].between(17, 19)) & 
        (hourly['is_weekend'] == 0)
    ).astype(int)
    # 简单的节假日：2023-01-01 元旦
    hourly['is_holiday'] = (hourly['hour_bucket'].dt.date == pd.to_datetime('2023-01-01').date()).astype(int)

    return hourly


def add_lag_features(df_hourly, lag_hours=3):
    """
    添加滞后特征（前 n 个小时的订单量），用于时序预测
    参数:
        df_hourly: prepare_hourly_demand 输出的 DataFrame
        lag_hours: 滞后阶数
    返回:
        添加滞后列并删除含 NaN 的行的新 DataFrame
    """
    df = df_hourly.sort_values('hour_bucket').copy()
    for lag in range(1, lag_hours + 1):
        df[f'lag_{lag}'] = df['demand'].shift(lag)
    # 删除首 lag_hours 行（因为缺少历史数据）
    df = df.dropna().reset_index(drop=True)
    return df


# ----------------------------- 2. 神经网络模型定义 -----------------------------
class DemandNN(nn.Module):
    """简单全连接网络，用于预测需求"""
    def __init__(self, input_dim):
        super(DemandNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x)


def train_neural_network(X_train, y_train, X_val, y_val, input_dim,
                         epochs=100, batch_size=32, lr=0.001, patience=10):
    """
    训练神经网络，采用早停策略
    返回已训练模型、训练损失列表、验证损失列表
    """
    # 转换为 PyTorch 张量
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train.values if isinstance(y_train, pd.Series) else y_train,
                             dtype=torch.float32).view(-1, 1)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val.values if isinstance(y_val, pd.Series) else y_val,
                           dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset = TensorDataset(X_val_t, y_val_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = DemandNN(input_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_train_loss = 0.0
        for Xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(Xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item() * Xb.size(0)
        train_loss = epoch_train_loss / len(train_dataset)
        train_losses.append(train_loss)

        # 验证
        model.eval()
        epoch_val_loss = 0.0
        with torch.no_grad():
            for Xb, yb in val_loader:
                pred = model(Xb)
                loss = criterion(pred, yb)
                epoch_val_loss += loss.item() * Xb.size(0)
        val_loss = epoch_val_loss / len(val_dataset)
        val_losses.append(val_loss)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # 早停
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # 保存最佳模型
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停于 epoch {epoch+1}")
                model.load_state_dict(best_model_state)
                break

    return model, train_losses, val_losses


# ----------------------------- 3. 主流程 -----------------------------
def run_m3(cleaned_data_path="data/cleaned_tripdata.parquet",
           output_dir="outputs",
           lag_hours=3,
           test_ratio=0.2):
    """
    执行 M3 模块：数据准备、模型训练、评估、保存
    """
    os.makedirs(output_dir, exist_ok=True)

    # ---------- 1. 加载清洗后数据 ----------
    print("正在加载清洗后的数据...")
    df = pd.read_parquet(cleaned_data_path)
    print(f"加载完成，共 {len(df):,} 条记录")

    # ---------- 2. 选择最热门区域 ----------
    top_zone = get_top_zone(df, top_n=1)
    print(f"预测目标区域（上客量最高的 PULocationID）: {top_zone}")

    # ---------- 3. 构造小时级需求时序 ----------
    hourly = prepare_hourly_demand(df, top_zone)
    print(f"原始小时级数据点: {len(hourly)}")

    # ---------- 4. 添加滞后特征 ----------
    hourly = add_lag_features(hourly, lag_hours=lag_hours)
    print(f"添加滞后特征后数据点: {len(hourly)}")

    # ---------- 5. 定义特征和目标 ----------
    feature_cols = ['hour', 'dayofweek', 'is_weekend', 'is_peak', 'is_holiday'] + [f'lag_{i}' for i in range(1, lag_hours+1)]
    X = hourly[feature_cols]
    y = hourly['demand']

    # ---------- 6. 按时间顺序划分训练/测试集 ----------
    split_idx = int(len(X) * (1 - test_ratio))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"训练集: {len(X_train)} 个样本, 测试集: {len(X_test)} 个样本")

    # ---------- 7. 标准化 ----------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---------- 8. 训练神经网络 ----------
    print("\n=== 训练神经网络 ===")
    nn_model, train_losses, val_losses = train_neural_network(
        X_train_scaled, y_train, X_test_scaled, y_test,
        input_dim=X_train_scaled.shape[1],
        epochs=100, batch_size=32, lr=0.001
    )

    # 预测并评估神经网络
    nn_model.eval()
    with torch.no_grad():
        nn_pred = nn_model(torch.tensor(X_test_scaled, dtype=torch.float32)).numpy().flatten()
    nn_mae = mean_absolute_error(y_test, nn_pred)
    nn_rmse = np.sqrt(mean_squared_error(y_test, nn_pred))
    print(f"神经网络 - MAE: {nn_mae:.2f}, RMSE: {nn_rmse:.2f}")

    # 绘制 Loss 曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Neural Network Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, 'nn_loss_curve.png'), dpi=150)
    plt.close()
    print("神经网络 loss 曲线已保存: nn_loss_curve.png")

    # ---------- 9. 训练随机森林 ----------
    print("\n=== 训练随机森林 ===")
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=1)
    rf_model.fit(X_train_scaled, y_train)
    rf_pred = rf_model.predict(X_test_scaled)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    print(f"随机森林 - MAE: {rf_mae:.2f}, RMSE: {rf_rmse:.2f}")

    # ---------- 10. 模型对比 ----------
    print("\n=== 模型对比 ===")
    print(f"{'指标':<10} {'神经网络':<15} {'随机森林':<15}")
    print(f"{'MAE':<10} {nn_mae:<15.2f} {rf_mae:<15.2f}")
    print(f"{'RMSE':<10} {nn_rmse:<15.2f} {rf_rmse:<15.2f}")

    # 保存对比结果到文本
    with open(os.path.join(output_dir, 'model_comparison.txt'), 'w', encoding='utf-8') as f:
        f.write("神经网络与随机森林对比分析\n")
        f.write("=" * 40 + "\n")
        f.write(f"神经网络 - MAE: {nn_mae:.2f}, RMSE: {nn_rmse:.2f}\n")
        f.write(f"随机森林 - MAE: {rf_mae:.2f}, RMSE: {rf_rmse:.2f}\n\n")
        f.write("结论：\n")
        if nn_mae < rf_mae:
            f.write("神经网络在MAE上优于随机森林，说明深度学习能够捕捉更复杂的非线性关系。\n")
        else:
            f.write("随机森林在MAE上优于神经网络，可能因为数据量较小或特征工程已足够线性。\n")
        f.write("随机森林训练速度更快，对中小规模数据鲁棒；神经网络需要更多调参，但潜力更大。\n")

    # ---------- 11. 保存模型和元数据 ----------
    # 随机森林
    joblib.dump(rf_model, os.path.join(output_dir, 'rf_model.pkl'))
    # 标准化器
    joblib.dump(scaler, os.path.join(output_dir, 'scaler.pkl'))
    # 神经网络权重
    torch.save(nn_model.state_dict(), os.path.join(output_dir, 'nn_model.pth'))
    # 元数据（特征列表、区域ID、滞后阶数等）
    meta = {
        'feature_cols': feature_cols,
        'target_zone': int(top_zone) if isinstance(top_zone, (np.integer, int)) else top_zone,
        'lag_hours': lag_hours,
        'nn_mae': nn_mae,
        'rf_mae': rf_mae
    }
    with open(os.path.join(output_dir, 'model_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n所有模型和元数据已保存至 {output_dir} 目录。")
    return nn_model, rf_model, scaler, meta


if __name__ == "__main__":
    run_m3()