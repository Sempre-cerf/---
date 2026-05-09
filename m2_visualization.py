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

# ----------------------------- 1. 加载清洗后数据 -----------------------------
def load_cleaned_data(data_path="data/cleaned_tripdata.parquet"):
    """加载 M1 处理后的数据"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"清洗后数据不存在：{data_path}\n请先运行 M1 数据处理模块生成 cleaned_tripdata.parquet")
    df = pd.read_parquet(data_path, engine='pyarrow')
    print(f"成功加载清洗后数据：{len(df)} 行，{len(df.columns)} 列")
    return df

# ----------------------------- 2. 分析1：出行需求时间规律 -----------------------------
def analysis_time_patterns(df, output_dir="outputs"):
    """
    绘制：
    (1) 分小时的平均订单量折线图（所有天平均）
    (2) 分小时、分工作日/周末的平均订单量对比折线图
    """
    # 确保有 pickup_hour 和 is_weekend 列
    if 'pickup_hour' not in df.columns or 'is_weekend' not in df.columns:
        raise ValueError("数据缺少 pickup_hour 或 is_weekend 列，请先运行 M1 特征工程")
    
    # 按小时聚合订单量（计算该小时内的总订单数，再除以天数得到平均每小时订单量）
    # 更合理：先按日期+小时分组，再平均每日每小时的订单数
    df['pickup_date'] = df['tpep_pickup_datetime'].dt.date
    hourly_counts = df.groupby(['pickup_date', 'pickup_hour']).size().reset_index(name='trip_count')
    avg_hourly = hourly_counts.groupby('pickup_hour')['trip_count'].mean().reset_index()
    
    # 图表1：分小时平均订单量
    plt.figure(figsize=(12, 5))
    plt.plot(avg_hourly['pickup_hour'], avg_hourly['trip_count'], marker='o', linestyle='-', color='steelblue')
    plt.title('Average Hourly Trip Demand (All Days)', fontsize=14)
    plt.xlabel('Hour of Day')
    plt.ylabel('Average Number of Trips')
    plt.xticks(range(0, 24))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hourly_demand_all.png'), dpi=150)
    plt.close()
    print("已保存：hourly_demand_all.png")
    
    # 图表2：分工作日/周末对比
    df['is_weekend_label'] = df['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
    hourly_weekend = df.groupby(['pickup_hour', 'is_weekend_label']).size().reset_index(name='trip_count')
    # 注意上面的 groupby 没有按日期平均，导致周末总天数少，数值偏低。下面修正：先按日期+小时+是否周末，再按小时+是否周末平均
    daily_hourly = df.groupby(['pickup_date', 'pickup_hour', 'is_weekend']).size().reset_index(name='daily_count')
    avg_hourly_weekend = daily_hourly.groupby(['pickup_hour', 'is_weekend'])['daily_count'].mean().reset_index()
    avg_hourly_weekend['is_weekend_label'] = avg_hourly_weekend['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
    
    plt.figure(figsize=(12, 5))
    for label, color in [('Weekday', 'royalblue'), ('Weekend', 'darkorange')]:
        subset = avg_hourly_weekend[avg_hourly_weekend['is_weekend_label'] == label]
        plt.plot(subset['pickup_hour'], subset['daily_count'], marker='o', label=label, color=color)
    plt.title('Average Hourly Trip Demand: Weekday vs Weekend', fontsize=14)
    plt.xlabel('Hour of Day')
    plt.ylabel('Average Number of Trips')
    plt.xticks(range(0, 24))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hourly_demand_weekday_weekend.png'), dpi=150)
    plt.close()
    print("已保存：hourly_demand_weekday_weekend.png")

# ----------------------------- 3. 分析2：区域热度分析 -----------------------------
def analysis_zone_popularity(df, output_dir="outputs", top_n=10):
    """
    上下客量最高的 TOP N 区域及高峰时段分布。
    由于数据集中没有直接的区域ID，我们使用 pickup_longitude/latitude 和 dropoff_longitude/latitude 进行粗略的区域热力。
    但为了符合题目要求“TOP 10 区域”，这里将经纬度四舍五入到0.01度作为区域标识（约1km格子）。
    实际项目中可以用 NYC 的 Taxi Zone 表，但为简化且不依赖额外文件，采用经纬度分箱。
    """
    # 检查是否有经纬度列
    if not all(col in df.columns for col in ['pickup_longitude', 'pickup_latitude']):
        print("警告：缺少经纬度字段，跳过区域热度分析")
        return
    
    # 定义区域：将经纬度四舍五入到0.01度（约1.1km）
    df['pickup_zone'] = df['pickup_longitude'].round(2).astype(str) + ',' + df['pickup_latitude'].round(2).astype(str)
    df['dropoff_zone'] = df['dropoff_longitude'].round(2).astype(str) + ',' + df['dropoff_latitude'].round(2).astype(str)
    
    # 统计上客量最多的TOP10区域
    pickup_counts = df['pickup_zone'].value_counts().head(top_n).reset_index()
    pickup_counts.columns = ['zone', 'pickup_count']
    
    # 统计下客量最多的TOP10区域
    dropoff_counts = df['dropoff_zone'].value_counts().head(top_n).reset_index()
    dropoff_counts.columns = ['zone', 'dropoff_count']
    
    # 图表1：TOP10上客区域柱状图
    plt.figure(figsize=(12, 6))
    sns.barplot(data=pickup_counts, x='pickup_count', y='zone', palette='viridis')
    plt.title(f'Top {top_n} Pickup Zones (by number of trips)', fontsize=14)
    plt.xlabel('Number of Trips')
    plt.ylabel('Zone (longitude,latitude)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top10_pickup_zones.png'), dpi=150)
    plt.close()
    print("已保存：top10_pickup_zones.png")
    
    # 图表2：TOP10下客区域柱状图
    plt.figure(figsize=(12, 6))
    sns.barplot(data=dropoff_counts, x='dropoff_count', y='zone', palette='magma')
    plt.title(f'Top {top_n} Dropoff Zones', fontsize=14)
    plt.xlabel('Number of Trips')
    plt.ylabel('Zone (longitude,latitude)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top10_dropoff_zones.png'), dpi=150)
    plt.close()
    print("已保存：top10_dropoff_zones.png")
    
    # 附加分析：高峰时段（定义早晚高峰小时：7-9和17-19）的TOP10上客区域
    peak_hours = [7,8,9,17,18,19]
    df_peak = df[df['pickup_hour'].isin(peak_hours)]
    peak_pickup_counts = df_peak['pickup_zone'].value_counts().head(top_n).reset_index()
    peak_pickup_counts.columns = ['zone', 'peak_pickup_count']
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=peak_pickup_counts, x='peak_pickup_count', y='zone', palette='rocket')
    plt.title(f'Top {top_n} Pickup Zones during Peak Hours (7-9am, 5-7pm)', fontsize=14)
    plt.xlabel('Number of Trips (Peak Hours)')
    plt.ylabel('Zone (longitude,latitude)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'top10_pickup_zones_peak.png'), dpi=150)
    plt.close()
    print("已保存：top10_pickup_zones_peak.png")

# ----------------------------- 4. 分析3：车费影响因素分析 -----------------------------
def analysis_fare_factors(df, output_dir="outputs"):
    """
    分析距离、时段、乘客人数与车费的关系。
    图表：
    (1) 行程距离 - 车费散点图（加回归线）
    (2) 箱线图：不同时段（高峰期/非高峰期）的车费分布
    (3) 箱线图：不同乘客人数的车费分布
    """
    # 距离 vs 车费
    plt.figure(figsize=(10, 6))
    # 采样部分数据避免过密（如果数据量 > 50万，随机抽样）
    sample_df = df if len(df) <= 500000 else df.sample(500000, random_state=42)
    plt.scatter(sample_df['trip_distance'], sample_df['fare_amount'], alpha=0.3, s=1, c='steelblue')
    # 添加趋势线
    z = np.polyfit(sample_df['trip_distance'], sample_df['fare_amount'], 1)
    p = np.poly1d(z)
    plt.plot(sample_df['trip_distance'].sort_values(), p(sample_df['trip_distance'].sort_values()), "r-", linewidth=2, label=f'Trend: fare = {z[0]:.2f}*dist + {z[1]:.2f}')
    plt.xlabel('Trip Distance (miles)')
    plt.ylabel('Fare Amount ($)')
    plt.title('Fare vs Distance with Linear Trend')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fare_vs_distance_scatter.png'), dpi=150)
    plt.close()
    print("已保存：fare_vs_distance_scatter.png")
    
    # 时段对比：高峰 vs 非高峰
    if 'is_peak_hour' in df.columns:
        plt.figure(figsize=(8, 6))
        df.boxplot(column='fare_amount', by='is_peak_hour', grid=False, patch_artist=True, 
                   boxprops=dict(facecolor='lightblue'), medianprops=dict(color='red'))
        plt.title('Fare Distribution by Peak/Off-Peak Hours')
        plt.suptitle('')  # 去掉自动添加的标题
        plt.xlabel('Is Peak Hour (0=Off-Peak, 1=Peak)')
        plt.ylabel('Fare Amount ($)')
        plt.xticks([1,2], ['Off-Peak', 'Peak'])  # boxplot的索引从1开始
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fare_by_peak.png'), dpi=150)
        plt.close()
        print("已保存：fare_by_peak.png")
    
    # 乘客人数 vs 车费（箱线图，只显示1-6人）
    if 'passenger_count' in df.columns:
        plt.figure(figsize=(10, 6))
        df_filtered = df[df['passenger_count'].between(1,6)]
        sns.boxplot(data=df_filtered, x='passenger_count', y='fare_amount', palette='Set3')
        plt.title('Fare Distribution by Passenger Count')
        plt.xlabel('Passenger Count')
        plt.ylabel('Fare Amount ($)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'fare_by_passenger_count.png'), dpi=150)
        plt.close()
        print("已保存：fare_by_passenger_count.png")

# ----------------------------- 5. 自选分析：行程时长与平均速度的关系，及速度分布 -----------------------------
def analysis_extra_speed_duration(df, output_dir="outputs"):
    """
    自选分析：行程时长与平均速度的关系，以及速度分布直方图。
    洞察：短途慢速（拥堵） vs 长途高速（畅通）
    """
    if 'avg_speed_mph' not in df.columns or 'trip_duration_min' not in df.columns:
        print("警告：缺少 avg_speed_mph 或 trip_duration_min 列，跳过自选分析")
        return
    
    # 过滤异常速度（>80mph 或 <1mph 可能不准确）
    df_speed = df[(df['avg_speed_mph'] > 1) & (df['avg_speed_mph'] < 80)].copy()
    
    # 图表1：散点图：行程时长（分钟） vs 平均速度
    plt.figure(figsize=(10, 6))
    sample_speed = df_speed if len(df_speed) <= 200000 else df_speed.sample(200000, random_state=42)
    plt.scatter(sample_speed['trip_duration_min'], sample_speed['avg_speed_mph'], alpha=0.3, s=1, c='darkgreen')
    plt.xlabel('Trip Duration (minutes)')
    plt.ylabel('Average Speed (mph)')
    plt.title('Trip Duration vs Average Speed')
    plt.xscale('log')  # 时长取对数更好看
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'duration_vs_speed.png'), dpi=150)
    plt.close()
    print("已保存：duration_vs_speed.png")
    
    # 图表2：速度分布直方图
    plt.figure(figsize=(10, 6))
    plt.hist(df_speed['avg_speed_mph'], bins=80, alpha=0.7, color='coral', edgecolor='black', linewidth=0.5)
    plt.xlabel('Average Speed (mph)')
    plt.ylabel('Number of Trips')
    plt.title('Distribution of Average Speed')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'speed_distribution.png'), dpi=150)
    plt.close()
    print("已保存：speed_distribution.png")
    
    # 额外：计算不同时段的平均速度（可选图表）
    if 'pickup_hour' in df.columns:
        hour_speed = df_speed.groupby('pickup_hour')['avg_speed_mph'].mean().reset_index()
        plt.figure(figsize=(12, 5))
        plt.bar(hour_speed['pickup_hour'], hour_speed['avg_speed_mph'], color='teal')
        plt.xlabel('Hour of Day')
        plt.ylabel('Average Speed (mph)')
        plt.title('Average Speed by Hour (Congestion Pattern)')
        plt.xticks(range(0,24))
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'speed_by_hour.png'), dpi=150)
        plt.close()
        print("已保存：speed_by_hour.png")

# ----------------------------- 6. 主流程 -----------------------------
def run_m2(cleaned_data_path="data/cleaned_tripdata.parquet", output_dir="outputs"):
    """执行M2所有分析并保存图表"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    df = load_cleaned_data(cleaned_data_path)
    
    # 分析1：时间规律
    analysis_time_patterns(df, output_dir)
    
    # 分析2：区域热度
    analysis_zone_popularity(df, output_dir, top_n=10)
    
    # 分析3：车费影响因素
    analysis_fare_factors(df, output_dir)
    
    # 分析4：自选（速度与时长）
    analysis_extra_speed_duration(df, output_dir)
    
    print("\nM2 模块执行完成！所有图表已保存至", output_dir)

if __name__ == "__main__":
    run_m2()