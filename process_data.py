import pandas as pd

# 读取原始数据
df = pd.read_csv('Airquality.csv')  # 替换为你的实际文件名

# 基本清洗：去除空值
df = df.dropna(subset=['timestamp', 'location_id', 'temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion'])

# 时间格式标准化（可选）
df['timestamp'] = pd.to_datetime(df['timestamp'])

# 如果 anomaly_label 字段有值则直接用，否则自动标注异常
if 'anomaly_label' in df.columns and df['anomaly_label'].notnull().any():
    # 直接用原始异常标签
    df['anomaly'] = df['anomaly_label']
else:
    # 自动标注异常（可根据实际需求调整规则）
    # 例：温度<10或>30，气体浓度>阈值，振动/噪音/运动超过阈值可视为异常
    df['anomaly'] = (
        (df['temp'] < 10) | (df['temp'] > 30) |
        (df['gas_level'] > df['gas_level'].quantile(0.95)) |  # 超过气体高分位
        (df['vibration'] > df['vibration'].quantile(0.95)) |
        (df['noise'] > df['noise'].quantile(0.95)) |
        (df['motion'] > df['motion'].quantile(0.95))
    ).astype(int)

# 保存预处理后的数据
df.to_csv('sensor_data.csv', index=False)

print("预处理完成，已保存为 sensor_data.csv。主要字段如下：\n", df.columns)