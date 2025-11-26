import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']         # Mac常见
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
import joblib
# 数据读取
df = pd.read_csv('sensor_data.csv')
features = ['temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion']
X = df[features].values
y = df['anomaly'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 转为Tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# 定义MLP模型
class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 2)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model = MLP(input_dim=len(features))
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# 训练，记录每一轮损失
losses = []
for epoch in range(50):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if epoch % 10 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

# 绘制损失曲线
plt.figure()
plt.plot(losses, marker='o')
plt.title('MLP训练损失曲线')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.tight_layout()
plt.savefig('mlp_loss_curve.png')
plt.show()
# 新增：保存损失曲线数据为joblib文件
joblib.dump(losses, 'mlp_loss_list.joblib')
print('训练损失曲线已保存为 mlp_loss_list.joblib')
# 测试
model.eval()
with torch.no_grad():
    test_outputs = model(X_test)
    predicted = torch.argmax(test_outputs, dim=1)
    accuracy = (predicted == y_test).float().mean()
    print(f"MLP 测试准确率: {accuracy:.4f}")

    # 混淆矩阵和详细报告
    cm = confusion_matrix(y_test.numpy(), predicted.numpy())
    print("详细报告:\n", classification_report(y_test.numpy(), predicted.numpy()))

    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('MLP混淆矩阵')
    plt.tight_layout()
    plt.savefig('mlp_confusion_matrix.png')
    plt.show()

# 保存模型参数
torch.save(model.state_dict(), 'mlp_model.pth')
