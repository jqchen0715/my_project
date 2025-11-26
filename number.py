import pandas as pd

df = pd.read_csv('sensor_data.csv')
print(df['anomaly'].value_counts())