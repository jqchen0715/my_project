import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ======================= 数据加载 =======================
df = pd.read_csv('sensor_data.csv')
features = ['temp', 'humidity', 'gas_level', 'vibration', 'noise', 'motion']

st.title("环境监测异常检测系统")
st.subheader("原始传感器数据")
st.dataframe(df.head())

# ==================== 数据准备 ==========================
X = df[features].values
y = df['anomaly'].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==================== 加载所有模型 ======================
clf = joblib.load('decision_tree_model.joblib')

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
mlp_model = MLP(input_dim=len(features))
mlp_model.load_state_dict(torch.load('mlp_model.pth', map_location='cpu'))
mlp_model.eval()

rf_model = joblib.load('random_forest_model.joblib')

# ==================== 模型选择 ======================
model_type = st.selectbox('选择模型', ['决策树', 'MLP', '随机森林'])

# 输入区：输入新数据
st.subheader("输入新传感器数据进行异常检测")
input_data = []
for f in features:
    val = st.number_input(f, value=float(df[f].mean()))
    input_data.append(val)

if st.button('检测异常'):
    if model_type == '决策树':
        pred = clf.predict([input_data])
        st.success('检测结果: {}'.format('异常' if pred[0] == 1 else '正常'))
    elif model_type == 'MLP':
        input_tensor = torch.tensor([input_data], dtype=torch.float32)
        output = mlp_model(input_tensor)
        pred = torch.argmax(output, dim=1).item()
        st.success('检测结果: {}'.format('异常' if pred == 1 else '正常'))
    elif model_type == '随机森林':
        pred = rf_model.predict([input_data])
        st.success('检测结果: {}'.format('异常' if pred[0] == 1 else '正常'))

# ================== 自动评估与可视化分区 ==================
st.header("模型性能评估与可视化")

# 1. 自动评估函数
def get_model_metrics_and_cm(model_name):
    if model_name == '决策树':
        y_pred = clf.predict(X_test)
    elif model_name == 'MLP':
        with torch.no_grad():
            input_tensor = torch.tensor(X_test, dtype=torch.float32)
            output = mlp_model(input_tensor)
            y_pred = torch.argmax(output, dim=1).numpy()
    elif model_name == '随机森林':
        y_pred = rf_model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    accuracy = report['accuracy']
    precision = report['macro avg']['precision']
    recall = report['macro avg']['recall']
    f1 = report['macro avg']['f1-score']
    return accuracy, precision, recall, f1, cm

acc_dt, prec_dt, rec_dt, f1_dt, cm_dt = get_model_metrics_and_cm('决策树')
acc_rf, prec_rf, rec_rf, f1_rf, cm_rf = get_model_metrics_and_cm('随机森林')
acc_mlp, prec_mlp, rec_mlp, f1_mlp, cm_mlp = get_model_metrics_and_cm('MLP')

metrics_dict = {
    '决策树': [acc_dt, prec_dt, rec_dt, f1_dt],
    '随机森林': [acc_rf, prec_rf, rec_rf, f1_rf],
    'MLP': [acc_mlp, prec_mlp, rec_mlp, f1_mlp]
}

# 2. 性能对比柱状图
st.subheader("三种模型性能对比柱状图")
models = ['决策树', '随机森林', 'MLP']
accuracy = [metrics_dict[m][0] for m in models]
precision = [metrics_dict[m][1] for m in models]
recall = [metrics_dict[m][2] for m in models]
f1 = [metrics_dict[m][3] for m in models]

x = np.arange(len(models))
width = 0.2
fig_bar, ax_bar = plt.subplots()
ax_bar.bar(x - width, accuracy, width, label='准确率')
ax_bar.bar(x, recall, width, label='召回率')
ax_bar.bar(x + width, f1, width, label='F1分数')
ax_bar.set_xticks(x)
ax_bar.set_xticklabels(models)
ax_bar.set_ylim(0, 1)
ax_bar.set_ylabel('指标值')
ax_bar.set_title('三种模型性能对比柱状图')
ax_bar.legend()
st.pyplot(fig_bar)

# 3. 混淆矩阵可视化（根据选择的模型）
st.subheader(f"{model_type}混淆矩阵")
if model_type == '决策树':
    cm = cm_dt
elif model_type == '随机森林':
    cm = cm_rf
elif model_type == 'MLP':
    cm = cm_mlp
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm)
ax_cm.set_xlabel('预测标签')
ax_cm.set_ylabel('真实标签')
ax_cm.set_title(f'{model_type}混淆矩阵')
st.pyplot(fig_cm)

# 4. MLP损失曲线可视化
if model_type == 'MLP':
    st.subheader("MLP训练损失曲线")
    try:
        loss_list = joblib.load('mlp_loss_list.joblib')
        fig_loss, ax_loss = plt.subplots()
        ax_loss.plot(loss_list)
        ax_loss.set_xlabel('训练轮数')
        ax_loss.set_ylabel('损失值')
        ax_loss.set_title('MLP训练损失曲线')
        st.pyplot(fig_loss)
    except:
        st.info("未找到MLP训练损失曲线数据文件。请在训练MLP时保存loss_list为mlp_loss_list.joblib。")

# 5. 异常分布可视化
st.subheader("异常分布可视化")
fig_anom, ax_anom = plt.subplots()
sns.countplot(x='anomaly', data=df, ax=ax_anom)
ax_anom.set_xticklabels(['正常', '异常'])
st.pyplot(fig_anom)

# 6. 特征分布箱线图
st.subheader("主要特征分布")
fig_feat, ax_feat = plt.subplots()
df[features].plot(kind='box', ax=ax_feat)
st.pyplot(fig_feat)

# 7. 系统说明
st.markdown("""
**说明**：  
- 支持三种模型的自动评估与可视化，单条新数据实时检测。  
- 模型文件需放在当前目录：`decision_tree_model.joblib`、`mlp_model.pth`、`random_forest_model.joblib`。  
- MLP损失曲线需训练时保存为`mlp_loss_list.joblib`。  
- 所有评估均在测试集（20%数据）完成。  
""")