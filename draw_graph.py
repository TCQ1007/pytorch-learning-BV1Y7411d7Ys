import numpy as np
import matplotlib. pyplot as plt

# Training Set 相同的索引代表一组样本
x_data = [1.0, 2.0, 3.0]
y_data = [2.0, 4.0, 6.0]

# 模型 forward >>> y=x*w
def forward(x) :
    return x * w
# 损失计算函数
def loss(x, y) :
    y_pred = forward(x)
    return (y_pred - y) * (y_pred - y)

# 权重和权重对应的损失值序列
w_list = []
mse_list = []

# np.arange 方法的作用
for w in np.arange(0.0, 4.1, 0.1):
    print("w=", w)
    l_sum = 0
    # zip 方法 会让for循环 把相同索引的数据成对拿出来
    for x_val, y_val in zip(x_data, y_data):
        y_pred_val = forward(x_val)
        loss_val = loss(x_val, y_val)
        l_sum += loss_val
        print ('\t', x_val, y_val, y_pred_val, loss_val)
    print ('MSE=', l_sum / 3)
    w_list. append (w)
    mse_list.append(l_sum / 3)


# draw
plt.plot(w_list, mse_list)
plt.ylabel('MSE')
plt.xlabel('w')
plt.show()
