import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
import os

# 获取脚本所在目录（作为根目录）
py_path = os.path.dirname(os.path.abspath(__file__))
# 定义sech函数
def sech(x):
    return 1 / torch.cosh(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 文件名列表
files = [
    os.path.join(py_path, "data", "All_pre_t_(0,10).mat"),
    os.path.join(py_path, "data", "All_pre_t_(10,20).mat"),
    os.path.join(py_path, "data", "All_pre_t_(20,30).mat"),
    os.path.join(py_path, "data", "All_pre_t_(30,40).mat"),
    os.path.join(py_path, "data", "All_pre_t_(40,50).mat"),
    os.path.join(py_path, "data", "All_pre_t_(50,60).mat"),
    os.path.join(py_path, "data", "All_pre_t_(60,70).mat"),
    os.path.join(py_path, "data", "All_pre_t_(70,80).mat"),
    os.path.join(py_path, "data", "All_pre_t_(80,90).mat"),
    os.path.join(py_path, "data", "All_pre_t_(90,100).mat")
]

u_all = []
exact_all = []

# 加载和reshape数据
for i, file in enumerate(files):
    data = scipy.io.loadmat(file)
    u = data['u'].reshape(1000, 100)
    u_all.append(u)
    print(f"{file}: {u.shape}")
    
    # 计算对应时间段的真实解
    t_start = i * 10
    t_end = (i + 1) * 10
    t = torch.linspace(t_start, t_end, 100)
    x = torch.linspace(0, 5, 1000)
    X, T = torch.meshgrid(x, t)
    X = X.reshape(-1, 1)
    T = T.reshape(-1, 1)
    X = X.to(device, dtype=torch.float32)
    T = T.to(device, dtype=torch.float32)
    a = 5
    c = 3 / 2
    exact = (c / 2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * X - 1 / 10 * c * T - a)) ** 2
    exact_cpu = exact.cpu().numpy().reshape(1000, 100)
    exact_all.append(exact_cpu)

# 拼接预测数据和真实数据
u_combined = np.concatenate(u_all, axis=1)
exact_combined = np.concatenate(exact_all, axis=1)
print(f"Combined predicted shape: {u_combined.shape}")  # 应该是 (1000, 1000)
print(f"Combined exact shape: {exact_combined.shape}")  # 应该是 (1000, 1000)

# 保存数据
scipy.io.savemat(os.path.join(py_path, 'combined_data.mat'), {'u': u_combined, 'exact': exact_combined})
x = torch.linspace(0, 5, 1000)
t = torch.linspace(0, 100, 1000)
X, T = torch.meshgrid(x, t)
X = X.reshape(-1, 1)
T = T.reshape(-1, 1)
X = X.to(device, dtype=torch.float32)
T = T.to(device, dtype=torch.float32)
# 将数据从GPU移动到CPU并转换为NumPy数组
X_cpu = X.cpu().numpy().reshape(1000, 1000)
T_cpu = T.cpu().numpy().reshape(1000, 1000)
exact_cpu = exact_combined


# 设置字体大小
plt.rcParams.update({'font.size': 30})
plt.rcParams.update({'xtick.labelsize': 30})
plt.rcParams.update({'ytick.labelsize': 30})


# 绘制二维图
plt.figure(figsize=(11, 9))
plt.pcolormesh(T_cpu, X_cpu, exact_cpu, shading='auto', cmap='seismic', rasterized=True)
cb = plt.colorbar(ticks=[0, 0.2, 0.4, 0.6])
cb.set_ticklabels(['0', '0.2', '0.4', '0.6'])
cb.ax.tick_params(labelsize=36)
plt.xticks([0, 50, 100])
plt.yticks([0, 2.5, 5], ['0', '2.5', '5'])
plt.xlabel('$t$', fontsize=36)
plt.ylabel('$x$', fontsize=36)
plt.title('Exact', fontsize=36)
# plt.annotate('(a)', xy=(1, 1), xycoords='axes fraction', fontsize=36, ha='right', va='bottom')
plt.savefig(os.path.join(py_path, 'all_real_solution.pdf'),dpi=600, bbox_inches='tight')
plt.savefig(os.path.join(py_path, 'all_real_solution.png'),dpi=600, bbox_inches='tight')
# plt.show()

# 绘制二维图
plt.figure(figsize=(11, 9))
plt.pcolormesh(T_cpu, X_cpu, u_combined, shading='auto', cmap='seismic', rasterized=True)
cb = plt.colorbar(ticks=[0, 0.2, 0.4, 0.6])
cb.set_ticklabels(['0', '0.2', '0.4', '0.6'])
cb.ax.tick_params(labelsize=36)
plt.xticks([0, 50, 100])
plt.yticks([0, 2.5, 5], ['0', '2.5', '5'])
plt.xlabel('$t$', fontsize=36)
plt.ylabel('$x$', fontsize=36)
plt.title('Ours', fontsize=36)
# plt.annotate('(b)', xy=(1, 1), xycoords='axes fraction', fontsize=36, ha='right', va='bottom')
plt.savefig(os.path.join(py_path, 'all_predicted_solution.pdf'),dpi=600, bbox_inches='tight')
plt.savefig(os.path.join(py_path, 'all_predicted_solution.png'),dpi=600, bbox_inches='tight')
# plt.show()

# 画出绝对误差图
abs_error = np.abs(exact_cpu - u_combined).reshape(1000, 1000)
plt.figure(figsize=(11, 9))
plt.pcolormesh(T_cpu, X_cpu, abs_error, shading='auto', cmap='seismic', rasterized=True)
cb = plt.colorbar(ticks=[0.0000001, 0.01, 0.02, 0.03])
cb.set_ticklabels(['0', '0.01', '0.02', '0.03'])
cb.ax.tick_params(labelsize=36)
plt.xticks([0, 50, 100])
plt.yticks([0, 2.5, 5], ['0', '2.5', '5'])
plt.xlabel('$t$', fontsize=36)
plt.ylabel('$x$', fontsize=36)
plt.title('Absolute Error', fontsize=36)
# plt.annotate('(c)', xy=(1, 1), xycoords='axes fraction', fontsize=36, ha='right', va='bottom')
plt.savefig(os.path.join(py_path, 'all_abs_error_1.pdf'),dpi=600, bbox_inches='tight')
plt.savefig(os.path.join(py_path, 'all_abs_error_1.png'),dpi=600, bbox_inches='tight')
# plt.show()


# 计算误差
exact_tensor = torch.tensor(exact_combined)
u_combined_tensor = torch.tensor(u_combined)

L2_error = torch.norm(exact_tensor - u_combined_tensor, p=2) / torch.norm(exact_tensor, p=2)
absolute_error = torch.mean(torch.abs(exact_tensor - u_combined_tensor))

print('预测数据相对误差: %e' % L2_error.item())
print('预测数据绝对误差: %e' % absolute_error.item())

output_file = os.path.join(py_path, "all_solution_error.txt")
with open(output_file, "w") as file:
    file.write('相对误差: %e\n' % L2_error.item())
    file.write('绝对误差: %e\n' % absolute_error.item())
