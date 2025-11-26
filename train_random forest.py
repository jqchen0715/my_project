import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_csv('sensor_data.csv')
features = ['temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion']
X = df[features]
y = df['anomaly']

# 数据标签分布检查
print(y.value_counts())

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 参数网格
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 8, 15,None],
    'max_features': ['sqrt', 'log2', None],
}

# 网格搜索交叉验证
rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)

# 输出最佳参数
print("最佳参数：", grid_search.best_params_)

# 用最佳参数训练模型
best_rf = grid_search.best_estimator_
y_pred = best_rf.predict(X_test)
print("随机森林准确率:", accuracy_score(y_test, y_pred))
print("详细报告:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('随机森林混淆矩阵')
plt.tight_layout()
plt.savefig('random_forest_confusion_matrix.png')
plt.show()

joblib.dump(best_rf, 'random_forest_model.joblib')
print('随机森林模型已保存为 random_forest_model.joblib')