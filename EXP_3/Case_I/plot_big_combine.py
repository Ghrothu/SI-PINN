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

# 创建网格用于绘图
x = torch.linspace(0, 5, 1000)
t = torch.linspace(0, 100, 1000)
X, T = torch.meshgrid(x, t)
X_cpu = X.cpu().numpy()
T_cpu = T.cpu().numpy()

# ---------------- 合并绘图 -----------------
fig, axes = plt.subplots(1, 3, figsize=(24, 6), 
                         gridspec_kw={'width_ratios': [1, 1, 1]})
plt.subplots_adjust(wspace=0.25)

# 统一字体大小
axis_label_size = 24
title_size = 26
tick_size = 24
cb_tick_size = 24

# 1. Exact
im0 = axes[0].pcolormesh(T_cpu, X_cpu, exact_combined, shading='auto', cmap='seismic', rasterized=True)
axes[0].set_xlabel('$t$', fontsize=axis_label_size)
axes[0].set_ylabel('$x$', fontsize=axis_label_size)
axes[0].set_title('Exact', fontsize=title_size)
axes[0].tick_params(labelsize=tick_size)
axes[0].set_xticks([0, 50, 100])
axes[0].set_yticks([0, 2.5, 5])
axes[0].set_yticklabels(['0', '2.5', '5'])
cb0 = fig.colorbar(im0, ax=axes[0], shrink=0.8, aspect=20, pad=0.05)
cb0.set_ticks([0, 0.2, 0.4, 0.6])
cb0.set_ticklabels(['0', '0.2', '0.4', '0.6'])
cb0.ax.tick_params(labelsize=cb_tick_size)

# 2. Ours (predicted)
im1 = axes[1].pcolormesh(T_cpu, X_cpu, u_combined, shading='auto', cmap='seismic', rasterized=True)
axes[1].set_xlabel('$t$', fontsize=axis_label_size)
axes[1].set_ylabel('$x$', fontsize=axis_label_size)
axes[1].set_title('Ours', fontsize=title_size)
axes[1].tick_params(labelsize=tick_size)
axes[1].set_xticks([0, 50, 100])
axes[1].set_yticks([0, 2.5, 5])
axes[1].set_yticklabels(['0', '2.5', '5'])
cb1 = fig.colorbar(im1, ax=axes[1], shrink=0.8, aspect=20, pad=0.05)
cb1.set_ticks([0, 0.2, 0.4, 0.6])
cb1.set_ticklabels(['0', '0.2', '0.4', '0.6'])
cb1.ax.tick_params(labelsize=cb_tick_size)

# 3. Absolute Error
abs_error = np.abs(exact_combined - u_combined)
err_max = abs_error.max()
# 自定义误差 colorbar 刻度（与原代码一致）
err_ticks = [0.0000001, 0.01, 0.02, 0.03]
err_labels = ['0', '0.01', '0.02', '0.03']
im2 = axes[2].pcolormesh(T_cpu, X_cpu, abs_error, shading='auto', cmap='seismic', rasterized=True)
axes[2].set_xlabel('$t$', fontsize=axis_label_size)
axes[2].set_ylabel('$x$', fontsize=axis_label_size)
axes[2].set_title('Absolute Error', fontsize=title_size)
axes[2].tick_params(labelsize=tick_size)
axes[2].set_xticks([0, 50, 100])
axes[2].set_yticks([0, 2.5, 5])
axes[2].set_yticklabels(['0', '2.5', '5'])
cb2 = fig.colorbar(im2, ax=axes[2], shrink=0.8, aspect=20, pad=0.05)
cb2.set_ticks(err_ticks)
cb2.set_ticklabels(err_labels)
cb2.ax.tick_params(labelsize=cb_tick_size)

# 保存组合图（PDF 和 PNG）
save_path_pdf = os.path.join(py_path, 'combined_solution.pdf')
save_path_png = os.path.join(py_path, 'combined_solution.png')
plt.savefig(save_path_pdf, dpi=600, bbox_inches='tight')
plt.savefig(save_path_png, dpi=600, bbox_inches='tight')
plt.close(fig)

# ---------------- 计算并输出误差（不变） ----------------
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