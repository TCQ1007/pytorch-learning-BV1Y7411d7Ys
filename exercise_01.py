import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # 用于3D绘图

# 训练数据（与原来相同）
x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

# 新的模型 forward：y = w * x + b
def forward(x, w, b):
    return w * x + b

# 损失函数不变：计算单个样本的平方误差
def loss(x, y, w, b):
    y_pred = forward(x, w, b)
    return (y_pred - y) ** 2

# 准备参数网格：w 从 0.0 到 4.0，b 从 -2.0 到 2.0，步长均为 0.1
w_vals = np.arange(0.0, 4.1, 0.1)
b_vals = np.arange(-2.0, 2.1, 0.1)

# 创建网格点坐标矩阵
W, B = np.meshgrid(w_vals, b_vals)

# 初始化 MSE 矩阵，形状与 W/B 相同
MSE = np.zeros_like(W)

# 遍历每个 (w, b) 组合，计算 MSE
for i in range(len(b_vals)):        # 行索引对应 b
    for j in range(len(w_vals)):    # 列索引对应 w
        w = W[i, j]
        b = B[i, j]
        l_sum = 0
        for x_val, y_val in zip(x_data, y_data):
            l_sum += loss(x_val, y_val, w, b)
        MSE[i, j] = l_sum / len(x_data)   # 均方误差

# 可视化方式一：3D 曲面图
fig = plt.figure(figsize=(12, 5))

ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(W, B, MSE, cmap='viridis')
ax1.set_xlabel('w')
ax1.set_ylabel('b')
ax1.set_zlabel('MSE')
ax1.set_title('3D Surface of MSE')

# 可视化方式二：等高线图（等值线）
ax2 = fig.add_subplot(122)
contour = ax2.contourf(W, B, MSE, levels=50, cmap='viridis')
ax2.set_xlabel('w')
ax2.set_ylabel('b')
ax2.set_title('Contour Plot of MSE')
fig.colorbar(contour, ax=ax2, label='MSE')

plt.tight_layout()
plt.show()