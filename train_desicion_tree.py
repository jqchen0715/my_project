import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']         # Mac常见
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 1. 读取数据
df = pd.read_csv('sensor_data.csv')

# 2. 特征选择（你可以调整 features 列表来选用不同的传感器数据）
features = ['temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion']
X = df[features]
y = df['anomaly']

# 3. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 4. 训练决策树模型
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# 5. 模型评估
y_pred = clf.predict(X_test)
print("准确率:", accuracy_score(y_test, y_pred))
print("详细报告:\n", classification_report(y_test, y_pred))

# 混淆矩阵可视化
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('混淆矩阵')
plt.show()

# 6. 保存模型
joblib.dump(clf, 'decision_tree_model.joblib')
print("模型已保存为 decision_tree_model.joblib")

# 7. 可选：对其他模型进行对比（如随机森林、MLP等）
# from sklearn.ensemble import RandomForestClassifier
# clf_rf = RandomForestClassifier(random_state=42)
# clf_rf.fit(X_train, y_train)
# print("随机森林准确率:", accuracy_score(y_test, clf_rf.predict(X_test)))
from sklearn.tree import DecisionTreeClassifier

# 训练模型
dt_model = DecisionTreeClassifier(max_depth=5)
dt_model.fit(X_train, y_train)

# 查看决策树实际深度
print("决策树实际深度:", dt_model.get_depth())