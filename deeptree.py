from sklearn.tree import DecisionTreeClassifier

# 训练模型
dt_model = DecisionTreeClassifier(max_depth=5)
dt_model.fit(X_train, y_train)

# 查看决策树实际深度
print("决策树实际深度:", dt_model.get_depth())