"""
M4: 智能问答接口 - 支持自然语言查询出行数据
支持问题类型：
1. 时段查询：某小时/某时段的平均订单量
2. 区域排名：上客/下客最多的TOP N区域
3. 需求预测：预测某区域在指定时间点的订单量
4. 费用估算：根据距离、时间、乘客数估算车费
5. 区域热度：某个区域的高峰时段分布
可选：接入大模型API（需提供API key）
"""

import os
import re
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from datetime import datetime
from sklearn.preprocessing import StandardScaler

# 导入M3中定义的神经网络结构（需保持一致）
from m3_prediction import DemandNN

# 可选：接入大模型API
try:
    import openai  # 或其他SDK
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

class TaxiQASystem:
    def __init__(self, data_path="data/cleaned_tripdata.parquet", 
                 model_dir="outputs", use_llm=False, llm_api_key=None):
        """
        初始化问答系统，加载数据、模型和必要组件
        """
        self.data_path = data_path
        self.model_dir = model_dir
        self.use_llm = use_llm and HAS_OPENAI
        self.df = None
        self.rf_model = None
        self.scaler = None
        self.nn_model = None
        self.model_meta = None
        
        self._load_data()
        self._load_models()
        
        if self.use_llm:
            self._setup_llm(llm_api_key)
    
    def _load_data(self):
        """加载清洗后的数据"""
        if os.path.exists(self.data_path):
            self.df = pd.read_parquet(self.data_path)
            # 预处理区域字段（与M2保持一致）
            if 'pickup_longitude' in self.df.columns:
                self.df['pickup_zone'] = (self.df['pickup_longitude'].round(2).astype(str) + ',' + 
                                          self.df['pickup_latitude'].round(2).astype(str))
            print(f"数据加载成功，共 {len(self.df)} 条记录")
        else:
            print(f"数据文件不存在: {self.data_path}，部分功能将不可用")
            self.df = pd.DataFrame()
    
    def _load_models(self):
        """加载训练好的模型和元数据"""
        # 随机森林和标准化器
        rf_path = os.path.join(self.model_dir, 'rf_model.pkl')
        scaler_path = os.path.join(self.model_dir, 'scaler.pkl')
        meta_path = os.path.join(self.model_dir, 'model_meta.json')
        nn_path = os.path.join(self.model_dir, 'nn_model.pth')
        
        if os.path.exists(rf_path):
            self.rf_model = joblib.load(rf_path)
            self.scaler = joblib.load(scaler_path)
        else:
            print("预测模型未找到，需求预测功能将不可用")
        
        if os.path.exists(meta_path):
            import json
            with open(meta_path, 'r') as f:
                self.model_meta = json.load(f)
            # 加载神经网络结构
            if os.path.exists(nn_path):
                input_dim = len(self.model_meta['feature_cols'])
                self.nn_model = DemandNN(input_dim)
                self.nn_model.load_state_dict(torch.load(nn_path, map_location='cpu'))
                self.nn_model.eval()
        else:
            print("模型元数据未找到")
    
    def _setup_llm(self, api_key):
        """配置大模型API（示例使用OpenAI，可替换为GLM/DeepSeek等）"""
        # 这里以OpenAI为例，实际使用时需要替换为自己的API
        openai.api_key = api_key
        self.llm_system_prompt = """
        你是一个智能出行助手，专门回答关于纽约出租车行程数据的问题。
        如果用户的问题可以通过系统内置的规则回答（如查询订单量、区域排名、费用估算等），请引导用户使用关键词。
        如果用户的问题超出系统能力，请给出合理建议或解释性回复，不要编造数据。
        回答要简洁、友好、准确。
        """
    
    # -------------------- 内置问答功能 --------------------
    def query_hourly_demand(self, hour, weekend=None):
        """查询特定小时的平均订单量（全局）"""
        if self.df.empty:
            return "数据未加载，无法查询"
        if 'pickup_hour' not in self.df.columns:
            return "数据缺少小时字段"
        if weekend is not None:
            sub_df = self.df[self.df['is_weekend'] == weekend]
        else:
            sub_df = self.df
        avg = sub_df[sub_df['pickup_hour'] == hour].shape[0] / len(sub_df['pickup_date'].unique())  # 粗略平均
        return f"在{'周末' if weekend else '工作日' if weekend is not None else '所有日子'}，{hour}点的平均订单量约为 {avg:.0f} 单。"
    
    def query_top_zones(self, top_n=5, trip_type='pickup'):
        """返回上客或下客最多的TOP N区域"""
        if self.df.empty:
            return "数据未加载"
        if trip_type == 'pickup':
            counts = self.df['pickup_zone'].value_counts().head(top_n)
            title = "上客量最多的区域"
        else:
            self.df['dropoff_zone'] = (self.df['dropoff_longitude'].round(2).astype(str) + ',' + 
                                       self.df['dropoff_latitude'].round(2).astype(str))
            counts = self.df['dropoff_zone'].value_counts().head(top_n)
            title = "下客量最多的区域"
        
        result = f"{title} TOP {top_n}：\n"
        for i, (zone, cnt) in enumerate(counts.items(), 1):
            result += f"{i}. 区域 {zone} : {cnt} 单\n"
        return result
    
    def predict_demand(self, datetime_str):
        """
        预测指定时间点（字符串格式 "YYYY-MM-DD HH:MM:SS"）的需求量
        使用随机森林模型（因为速度更快）
        """
        if self.rf_model is None or self.scaler is None or self.model_meta is None:
            return "预测模型未就绪，请先运行M3训练模型"
        try:
            dt = pd.to_datetime(datetime_str)
            # 构造特征（与训练时一致）
            hour = dt.hour
            dayofweek = dt.dayofweek
            is_weekend = 1 if dayofweek >= 5 else 0
            is_peak = 1 if ((hour in range(7,10) or hour in range(17,20)) and not is_weekend) else 0
            is_holiday = 1 if dt.date() == pd.to_datetime('2023-01-01').date() else 0
            # lag特征：这里需要最近3个小时的历史订单量，但实际系统无法实时获取，用平均值或默认值代替
            # 简化：使用训练数据的平均值填充
            lag_1, lag_2, lag_3 = 100, 100, 100  # 只是一个示例，实际应查询历史数据
            features = np.array([[hour, dayofweek, is_weekend, is_peak, is_holiday, lag_1, lag_2, lag_3]])
            features_scaled = self.scaler.transform(features)
            pred = self.rf_model.predict(features_scaled)[0]
            return f"预测 {datetime_str} 在热门区域 {self.model_meta['target_zone']} 的需求量约为 {pred:.0f} 单。"
        except Exception as e:
            return f"预测失败：{e}"
    
    def estimate_fare(self, distance, passenger_count=1, hour=None):
        """估算车费：基于距离的线性模型 + 高峰时段附加费"""
        base_fare = 2.5 + distance * 2.5  # 简单的线性估算（实际数据可能不同）
        if hour is not None and ((hour in range(7,10) or hour in range(17,20))):
            base_fare *= 1.2  # 高峰加价20%
        if passenger_count > 4:
            base_fare += 2.0  # 超员附加费
        return f"估算车费为 ${base_fare:.2f}（距离 {distance} 英里，乘客 {passenger_count} 人）"
    
    def zone_peak_info(self, zone=None):
        """查询某区域的高峰时段分布"""
        if self.df.empty:
            return "数据未加载"
        if zone is None:
            # 默认使用最热门区域
            zone = self.df['pickup_zone'].value_counts().index[0]
        zone_data = self.df[self.df['pickup_zone'] == zone]
        if len(zone_data) == 0:
            return f"未找到区域 {zone}"
        # 按小时聚合
        hourly_counts = zone_data.groupby('pickup_hour').size()
        peak_hour = hourly_counts.idxmax()
        return f"区域 {zone} 的高峰时段是 {peak_hour} 点，该时段订单量占全天的 {hourly_counts[peak_hour]/hourly_counts.sum()*100:.1f}%"
    
    # -------------------- 自然语言路由 --------------------
    def parse_and_answer(self, question):
        """解析自然语言问题并返回答案"""
        q = question.lower().strip()
        
        # 1. 时段查询（包含"多少单"、"订单量"、"几点"等）
        if re.search(r'(\d+)\s*点', q) or re.search(r'(\d+)\s*小时', q):
            hour_match = re.search(r'(\d+)', q)
            if hour_match:
                hour = int(hour_match.group(1))
                if hour < 0 or hour > 23:
                    return "小时应在0-23之间"
                # 判断是否周末
                if '周末' in q:
                    weekend = 1
                elif '工作日' in q:
                    weekend = 0
                else:
                    weekend = None
                return self.query_hourly_demand(hour, weekend)
        
        # 2. 区域排名（包含"top"、"前几"、"最多"、"区域"）
        if re.search(r'(top|前|最多|排名)', q) and re.search(r'(区域|上客|下客)', q):
            # 提取数字
            num_match = re.search(r'(\d+)', q)
            top_n = int(num_match.group(1)) if num_match else 5
            if '下客' in q:
                return self.query_top_zones(top_n, 'dropoff')
            else:
                return self.query_top_zones(top_n, 'pickup')
        
        # 3. 需求预测（包含"预测"、"将来"、"明天"等）
        if re.search(r'(预测|未来|将来|明天)', q):
            # 尝试提取日期时间
            date_match = re.search(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})', q)
            if date_match:
                return self.predict_demand(date_match.group(1))
            else:
                return "请提供一个具体的日期时间，例如 '2023-01-15 14:00:00'"
        
        # 4. 费用估算（包含"费用"、"车费"、"多少钱"）
        if re.search(r'(费用|车费|多少钱)', q):
            # 提取距离
            dist_match = re.search(r'(\d+(?:\.\d+)?)\s*英里', q)
            if dist_match:
                dist = float(dist_match.group(1))
                passenger_match = re.search(r'(\d+)\s*人', q)
                passenger = int(passenger_match.group(1)) if passenger_match else 1
                hour_match = re.search(r'(\d+)\s*点', q)
                hour = int(hour_match.group(1)) if hour_match else None
                return self.estimate_fare(dist, passenger, hour)
            else:
                return "请提供行程距离（英里），例如 '5英里'"
        
        # 5. 区域热度（包含"高峰"、"区域"、"热度"）
        if re.search(r'(高峰|热度)', q):
            zone_match = re.search(r'区域\s*([\d\.,]+)', q)
            if zone_match:
                zone = zone_match.group(1)
            else:
                zone = None
            return self.zone_peak_info(zone)
        
        # 6. 如果启用大模型，调用API
        if self.use_llm:
            return self._ask_llm(question)
        else:
            return "抱歉，我没有理解您的问题。请尝试询问：'几点订单量最多？'、'TOP5上客区域'、'预测2023-01-15 14:00:00的需求'、'5英里多少钱'、'区域热度'等。"
    
    def _ask_llm(self, question):
        """调用大模型API进行回答（示例使用OpenAI）"""
        if not HAS_OPENAI:
            return "未配置大模型API，请设置api_key并安装openai库"
        try:
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.llm_system_prompt},
                    {"role": "user", "content": question}
                ],
                temperature=0.7,
                max_tokens=300
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"调用大模型失败：{e}"
    
    def interactive_loop(self):
        """命令行交互循环"""
        print("\n===== 出租车出行智能问答系统 =====")
        print("支持问题示例：")
        print("  - 14点的订单量有多少？")
        print("  - 周末上午10点平均多少单？")
        print("  - TOP5上客区域")
        print("  - 预测2023-01-15 14:00:00的需求")
        print("  - 5英里大概多少钱？")
        print("  - 区域热度")
        print("输入 'exit' 退出系统\n")
        while True:
            user_input = input("你: ")
            if user_input.lower() in ['exit', 'quit', '退出']:
                print("再见！")
                break
            answer = self.parse_and_answer(user_input)
            print(f"系统: {answer}\n")

# ----------------------------- 主入口 -----------------------------
def run_m4(use_llm=False, llm_api_key=None):
    qa = TaxiQASystem(use_llm=use_llm, llm_api_key=llm_api_key)
    qa.interactive_loop()

if __name__ == "__main__":
    run_m4()