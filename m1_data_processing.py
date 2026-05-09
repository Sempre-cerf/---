"""
M1: 数据处理模块 - 纽约黄色出租车出行数据清洗与特征工程
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

# ----------------------------- 1. 数据加载 -----------------------------
def load_data(file_path: str) -> pd.DataFrame:
    """
    加载Parquet格式的出租车行程数据。
    若文件不存在，打印提示信息并返回空DataFrame。
    """
    if not os.path.exists(file_path):
        print(f"错误：数据文件 {file_path} 不存在！")
        print("请从 https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page 下载")
        print("2023年1月的黄色出租车行程数据（Parquet格式），并放置于 data/ 目录下。")
        return pd.DataFrame()
    
    # 使用 pyarrow 引擎读取 Parquet，速度快且内存友好
    try:
        df = pd.read_parquet(file_path, engine='pyarrow')
        print(f"成功加载数据：{len(df)} 行，{len(df.columns)} 列")
        return df
    except Exception as e:
        print(f"加载失败：{e}")
        return pd.DataFrame()

# ----------------------------- 2. 数据质量报告 -----------------------------
def generate_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    生成数据质量报告：
    - 每列缺失数量及缺失率
    - 数值型列的异常值统计（负值、零值，根据业务逻辑定义）
    返回DataFrame格式的报告。
    """
    if df.empty:
        return pd.DataFrame()
    
    report = []
    for col in df.columns:
        missing_cnt = df[col].isna().sum()
        missing_rate = missing_cnt / len(df) * 100
        
        # 对关键数值字段定义异常统计
        abnormal_cnt = 0
        if col in ['trip_distance', 'fare_amount', 'total_amount', 'passenger_count']:
            # 距离、金额不能为负，乘客数不能为负
            if col in ['trip_distance', 'fare_amount', 'total_amount']:
                abnormal_cnt = (df[col] < 0).sum()
            elif col == 'passenger_count':
                abnormal_cnt = (df[col] < 0).sum()
        elif col == 'trip_duration':  # 我们自己后面可能会生成，暂时不管
            pass
        
        report.append({
            'Column': col,
            'Data_Type': df[col].dtype,
            'Missing_Count': missing_cnt,
            'Missing_Rate(%)': round(missing_rate, 2),
            'Abnormal_Count': abnormal_cnt if abnormal_cnt > 0 else np.nan
        })
    
    report_df = pd.DataFrame(report)
    print("\n===== 数据质量报告 =====")
    print(report_df.to_string(index=False))
    return report_df

# ----------------------------- 3. 数据清洗 -----------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    清洗数据，删除无效记录，并提供清洗理由注释。
    清洗步骤：
    1. 删除缺失关键字段（tpep_pickup_datetime, tpep_dropoff_datetime, passenger_count, trip_distance, fare_amount）的行
    2. 删除行程距离 <= 0 或 里程异常大的（> 100英里，可根据实际调整）
    3. 删除车费金额 <= 0 或 > 1000美元（避免异常高额）
    4. 删除乘客数 <= 0 或 > 6（出租车最多载6人）
    5. 删除起止时间异常（dropoff早于pickup，或行程时间小于1分钟或大于24小时）
    6. 删除坐标异常（pickup/dropoff纬度或经度为0，或者超出纽约合理范围：经度[-74.05, -73.75]，纬度[40.6, 40.9]）
    """
    if df.empty:
        return df
    
    original_len = len(df)
    
    # 1. 删除缺失关键字段
    required_cols = ['tpep_pickup_datetime', 'tpep_dropoff_datetime', 'passenger_count', 'trip_distance', 'fare_amount']
    df_clean = df.dropna(subset=required_cols)
    after_na = len(df_clean)
    print(f"删除关键字段缺失记录：删除 {original_len - after_na} 行")
    
    # 2. 距离过滤
    df_clean = df_clean[(df_clean['trip_distance'] > 0) & (df_clean['trip_distance'] <= 100)]
    after_dist = len(df_clean)
    print(f"删除距离<=0或>100英里记录：删除 {after_na - after_dist} 行")
    
    # 3. 车费过滤
    df_clean = df_clean[(df_clean['fare_amount'] > 0) & (df_clean['fare_amount'] <= 1000)]
    after_fare = len(df_clean)
    print(f"删除车费<=0或>1000美元记录：删除 {after_dist - after_fare} 行")
    
    # 4. 乘客数过滤
    df_clean = df_clean[(df_clean['passenger_count'] > 0) & (df_clean['passenger_count'] <= 6)]
    after_pass = len(df_clean)
    print(f"删除乘客数<=0或>6记录：删除 {after_fare - after_pass} 行")
    
    # 5. 时间逻辑过滤
    # 将字符串转为datetime（如果还不是datetime类型）
    df_clean['tpep_pickup_datetime'] = pd.to_datetime(df_clean['tpep_pickup_datetime'])
    df_clean['tpep_dropoff_datetime'] = pd.to_datetime(df_clean['tpep_dropoff_datetime'])
    
    # 计算行程时长（秒）
    df_clean['trip_duration_sec'] = (df_clean['tpep_dropoff_datetime'] - df_clean['tpep_pickup_datetime']).dt.total_seconds()
    df_clean = df_clean[(df_clean['trip_duration_sec'] >= 60) & (df_clean['trip_duration_sec'] <= 86400)]  # 1分钟到24小时
    after_time = len(df_clean)
    print(f"删除起止时间异常记录（时长<1分钟或>24小时）：删除 {after_pass - after_time} 行")
    
    # 6. 坐标过滤（如果存在经纬度字段）
    coord_cols = ['pickup_latitude', 'pickup_longitude', 'dropoff_latitude', 'dropoff_longitude']
    if all(col in df_clean.columns for col in coord_cols):
        # 合理范围：纽约市大致经纬度
        lat_range = (40.6, 40.9)
        lon_range = (-74.05, -73.75)
        cond = (df_clean['pickup_latitude'].between(*lat_range) & 
                df_clean['pickup_longitude'].between(*lon_range) &
                df_clean['dropoff_latitude'].between(*lat_range) &
                df_clean['dropoff_longitude'].between(*lon_range))
        before_coord = len(df_clean)
        df_clean = df_clean[cond]
        after_coord = len(df_clean)
        print(f"删除坐标异常记录（超出纽约合理范围）：删除 {before_coord - after_coord} 行")
    else:
        print("警告：缺少经纬度字段，跳过坐标过滤")
    
    print(f"清洗完成：原始 {original_len} 行 -> 保留 {len(df_clean)} 行，删除率 {((original_len - len(df_clean))/original_len*100):.1f}%")
    return df_clean.reset_index(drop=True)

# ----------------------------- 4. 特征工程 -----------------------------
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    从行程时间中提取时间特征，并设计至少2个衍生特征。
    基础特征：小时、星期、是否高峰时段
    衍生特征1：行程时长（分钟）——已在清洗中计算了秒，现转为分钟
    衍生特征2：平均速度（英里/小时）= 距离 / (时长小时)
    """
    if df.empty:
        return df
    
    # 确保datetime类型
    df['tpep_pickup_datetime'] = pd.to_datetime(df['tpep_pickup_datetime'])
    df['tpep_dropoff_datetime'] = pd.to_datetime(df['tpep_dropoff_datetime'])
    
    # 提取小时、星期
    df['pickup_hour'] = df['tpep_pickup_datetime'].dt.hour
    df['pickow_day_of_week'] = df['tpep_pickup_datetime'].dt.dayofweek  # 0=周一, 6=周日
    df['is_weekend'] = df['pickow_day_of_week'].isin([5, 6]).astype(int)
    
    # 定义高峰时段：工作日早晚高峰 7-9点 和 17-19点
    def is_peak_hour(hour, is_weekend):
        if is_weekend:
            return 0
        return 1 if (hour in range(7, 10)) or (hour in range(17, 20)) else 0
    
    df['is_peak_hour'] = df.apply(lambda row: is_peak_hour(row['pickup_hour'], row['is_weekend']), axis=1)
    
    # 衍生特征1：行程时长（分钟）
    df['trip_duration_min'] = df['trip_duration_sec'] / 60.0
    
    # 衍生特征2：平均速度（英里/小时）
    df['avg_speed_mph'] = df['trip_distance'] / (df['trip_duration_sec'] / 3600.0)
    # 处理可能的无穷大（若时长为0，但已清洗掉）保持有限值
    df['avg_speed_mph'].replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # 可选：价格相关衍生特征，如每英里单价
    df['fare_per_mile'] = df['fare_amount'] / df['trip_distance']
    df['fare_per_mile'].replace([np.inf, -np.inf], np.nan, inplace=True)
    
    print("特征工程完成：新增 pickup_hour, pickow_day_of_week, is_weekend, is_peak_hour, trip_duration_min, avg_speed_mph, fare_per_mile")
    return df

# ----------------------------- 5. 主流程（M1模块入口） -----------------------------
def run_m1(data_dir="data", output_dir="outputs", raw_filename="yellow_tripdata_2023-01.parquet"):
    """
    执行M1模块全部流程：
    加载 -> 质量报告 -> 清洗 -> 特征工程 -> 保存清洗后数据到 data/cleaned_tripdata.parquet
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 加载数据
    file_path = os.path.join(data_dir, raw_filename)
    df = load_data(file_path)
    if df.empty:
        print("数据加载失败，M1模块中止。")
        return None
    
    # 2. 质量报告（原始数据）
    raw_report = generate_quality_report(df)
    raw_report.to_csv(os.path.join(output_dir, "data_quality_report_raw.csv"), index=False)
    print("原始数据质量报告已保存至 outputs/data_quality_report_raw.csv")
    
    # 3. 清洗
    df_cleaned = clean_data(df)
    
    # 4. 特征工程
    df_featured = feature_engineering(df_cleaned)
    
    # 5. 保存清洗后特征数据（供后续模块使用）
    cleaned_path = os.path.join(data_dir, "cleaned_tripdata.parquet")
    df_featured.to_parquet(cleaned_path, index=False, engine='pyarrow')
    print(f"清洗并特征化后的数据已保存至 {cleaned_path}")
    
    # 生成清洗后的质量报告（可选）
    clean_report = generate_quality_report(df_featured)
    clean_report.to_csv(os.path.join(output_dir, "data_quality_report_cleaned.csv"), index=False)
    print("清洗后数据质量报告已保存至 outputs/data_quality_report_cleaned.csv")
    
    return df_featured

if __name__ == "__main__":
    # 执行 M1 模块（可直接运行测试）
    df_final = run_m1()
    if df_final is not None:
        print("\nM1模块执行完毕，数据准备就绪。")
        print("前5行预览：")
        print(df_final.head())
        print(f"最终数据集形状：{df_final.shape}")
        """
M2: 分析可视化模块 - 纽约黄色出租车出行数据分析
要求：4项分析，每项至少1张图表，自动保存至 outputs/ 目录
1. 出行需求时间规律（分小时、分工作日/周末展示平均订单量）
2. 区域热度分析（上下客量最高的 TOP 10 区域及高峰时段分布）
3. 车费影响因素分析（距离、时段、乘客人数与车费的关系）
4. 自选一项分析（建议：行程时长与速度的关系，或付款方式分布）
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置绘图风格和中文显示（避免中文乱码）
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")
# 如果有中文字体需求，可取消下面注释并指定系统已有的中文字体（如SimHei）
# plt.rcParams['font.sans-serif'] = ['SimHei']   # 用于显示中文
# plt.rcParams['axes.unicode_minus'] = False     # 解决负号显示问题

