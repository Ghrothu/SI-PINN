import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
import os

# 获取脚本所在目录（作为根目录）
py_path = os.path.dirname(os.path.abspath(__file__))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 文件名列表（原始数据位于 data 子目录下）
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

# 初始化空列表，用于存储数据
all_u_data = []
all_t_data = []

# 逐个文件加载并处理
for file in files:
    data = scipy.io.loadmat(file)          # 直接从完整路径加载
    u = data['u']
    t = data['t'].flatten()[:, None]
    u_data = torch.from_numpy(u).to(device, dtype=torch.float32)
    t_data = torch.from_numpy(t).to(device, dtype=torch.float32)
    all_u_data.append(u_data)
    all_t_data.append(t_data)

# 将所有数据整合到一个张量中
all_u_data = torch.cat(all_u_data, dim=0)
all_t_data = torch.cat(all_t_data, dim=0)

# 将张量转换回numpy数组
all_u_data_np = all_u_data.cpu().numpy()
all_t_data_np = all_t_data.cpu().numpy()

# 保存整合后的数据到脚本所在目录（不再放在 data 子目录）
combined_mat_path = os.path.join(py_path, "combined_data.mat")
scipy.io.savemat(combined_mat_path, {'u': all_u_data_np})

# 提取数据用于绘图
combined_data = scipy.io.loadmat(combined_mat_path)
u = torch.from_numpy(combined_data['u']).to(device, dtype=torch.float32).flatten()

# 画图
t_plot = torch.linspace(0, 100, 10000).to(device)
exact = 0.1 * t_plot + torch.sin(t_plot)

plt.rcParams.update({'xtick.labelsize': 30})
plt.rcParams.update({'ytick.labelsize': 30})
plt.rcParams.update({'axes.linewidth': 2})
plt.rcParams.update({'axes.labelweight': 'normal'})

plt.figure(figsize=(15, 9))
plt.plot(t_plot.cpu().numpy(), exact.cpu().numpy(), label='Exact', linewidth=5)
plt.plot(t_plot.cpu().numpy(), u.cpu().numpy(), label='Ours', linestyle='--', linewidth=5)
plt.yticks([0, 5, 10])
plt.xlabel('$t$', fontsize=40)
plt.ylabel('$u$', fontsize=40)
plt.legend(fontsize=36,frameon=False )

# 设置横轴刻度为 0, 50, 100
plt.xticks([0, 50, 100])

# 保存图片到脚本所在目录
fig_path = os.path.join(py_path, "all_solution.pdf")
plt.savefig(fig_path, dpi=600, bbox_inches='tight')
# plt.show()

# 计算误差
exact_interp = 0.1 * t_plot + torch.sin(t_plot)
relative_errors = torch.abs((exact_interp - u) / exact_interp)

# 打印并保存误差
L2_error = torch.norm(exact_interp - u, p=2) / torch.norm(exact_interp, p=2)
absolute_error = torch.mean(torch.abs(exact_interp - u))

print('relative error: %e' % L2_error.item())
print('absolute error: %e' % absolute_error.item())

# 保存误差文本到脚本所在目录
output_file = os.path.join(py_path, "all_solution_error.txt")
with open(output_file, "w") as file:
    file.write('relative error: %e\n' % L2_error.item())
    file.write('absolute error: %e\n' % absolute_error.item())