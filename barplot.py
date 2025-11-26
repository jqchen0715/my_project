import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']         # Mac常见
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号
# 你的模型评估结果，填入实际值
# 示例数据（请替换为你自己的结果）
models = ['决策树', '随机森林', 'MLP']
accuracy = [0.99, 0.99, 0.92]     # 准确率
recall = [0.99, 0.99, 0.50]       # 召回率
f1 = [0.97, 0.97, 0.48]           # F1分数

# 柱状图参数
x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(8, 6))
plt.bar(x - width, accuracy, width, label='准确率', color='#4e79a7')
plt.bar(x, recall, width, label='召回率', color='#f28e2b')
plt.bar(x + width, f1, width, label='F1分数', color='#76b7b2')

plt.xticks(x, models, fontproperties='Arial Unicode MS', fontsize=14)
plt.ylim(0, 1)
plt.xlabel('模型类型', fontproperties='Arial Unicode MS', fontsize=16)
plt.ylabel('指标值', fontproperties='Arial Unicode MS', fontsize=16)
plt.title('三种模型性能对比柱状图', fontproperties='Arial Unicode MS', fontsize=18)
plt.legend(prop={'family': 'Arial Unicode MS', 'size': 14})
plt.tight_layout()
plt.savefig('model_performance_barplot.png')
plt.show()