import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']         # Mac常见
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
# 读取预处理后的数据
df = pd.read_csv('sensor_data.csv')

# 转换时间格式
df['timestamp'] = pd.to_datetime(df['timestamp'])

# 1. 异常样本比例统计
anomaly_count = df['anomaly'].value_counts()
plt.figure(figsize=(5,4))
sns.barplot(x=anomaly_count.index, y=anomaly_count.values)
plt.xticks([0,1], ['正常','异常'])
plt.xlabel('标签')
plt.ylabel('数量')
plt.title('异常与正常样本数量')
plt.show()

# 2. 温度与湿度的散点图，按异常标记颜色
plt.figure(figsize=(8,6))
sns.scatterplot(x='temp', y='humidity', hue='anomaly', data=df, palette='coolwarm', alpha=0.6)
plt.title('温度与湿度分布（异常标记）')
plt.show()

# 3. 各传感器分布直方图（可选多维展示）
features = ['temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion']
df[features].hist(figsize=(12,8), bins=30)
plt.suptitle('各传感器特征分布')
plt.show()

# 4. 不同location的异常比例（如有多个地点）
if 'location_id' in df.columns:
    plt.figure(figsize=(8,5))
    location_anomaly = df.groupby('location_id')['anomaly'].mean()
    location_anomaly.plot(kind='bar')
    plt.ylabel('异常比例')
    plt.title('不同地点的异常比例')
    plt.show()

# 5. 时间序列分析（温度/湿度随时间变化，可选叠加异常点）
plt.figure(figsize=(12,5))
plt.plot(df['timestamp'], df['temp'], label='Temperature')
plt.plot(df['timestamp'], df['humidity'], label='Humidity')
plt.scatter(df.loc[df['anomaly']==1, 'timestamp'], df.loc[df['anomaly']==1, 'temp'], color='red', label='异常温度', s=10)
plt.legend()
plt.xlabel('时间')
plt.ylabel('数值')
plt.title('温湿度时序变化与异常点')
plt.show()