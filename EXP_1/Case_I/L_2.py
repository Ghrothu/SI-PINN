import numpy as np
import scipy.io
import torch
import matplotlib.pyplot as plt
import os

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
    u = data['u']
    
    # 检查数组形状并调整
    print(f"{file}: original shape {u.shape}")
    
    # 如果u是一维数组(1000,)，需要reshape
    if u.ndim == 1:
        if len(u) == 1000:
            # 如果是1000个元素的一维数组，可能是100×10或其他组合
            # 尝试不同的reshape方式
            try:
                u = u.reshape(100, 10)  # 或者尝试其他合理的组合
                print(f"Reshaped to {u.shape}")
            except:
                # 如果reshape失败，保持原状或尝试其他方法
                print("Cannot reshape, keeping original shape")
        elif len(u) == 100000:
            u = u.reshape(1000, 100)
            print(f"Reshaped to {u.shape}")
    elif u.ndim == 2:
        # 如果已经是二维数组，检查是否需要转置
        if u.shape[0] == 100 and u.shape[1] == 1000:
            u = u.T  # 转置为(1000, 100)
            print(f"Transposed to {u.shape}")
        elif u.shape[0] == 1000 and u.shape[1] == 100:
            print(f"Already correct shape {u.shape}")
        else:
            print(f"Unexpected 2D shape {u.shape}")
    
    u_all.append(u)
    
    # 计算对应时间段的真实解
    t_start = i * 10
    t_end = (i + 1) * 10
    t = torch.linspace(t_start, t_end, u.shape[1])  # 根据u的实际列数调整
    x = torch.linspace(0, 2 * torch.pi, u.shape[0])  # 根据u的实际行数调整
    X, T = torch.meshgrid(x, t, indexing='ij')
    X = X.reshape(-1, 1)
    T = T.reshape(-1, 1)
    X = X.to(device, dtype=torch.float32)
    T = T.to(device, dtype=torch.float32)
    exact = torch.sin(X - 1*T)
    exact_cpu = exact.cpu().numpy().reshape(u.shape[0], u.shape[1])
    exact_all.append(exact_cpu)

# 检查所有数组的形状是否一致
shapes = [u.shape for u in u_all]
print(f"All u shapes: {shapes}")

# 如果形状不一致，需要调整
if len(set(shapes)) > 1:
    print("Warning: Inconsistent shapes detected!")
    # 找到最小的行和列
    min_rows = min([s[0] for s in shapes])
    min_cols = min([s[1] for s in shapes])
    
    # 调整所有数组到相同大小
    u_all_adjusted = []
    exact_all_adjusted = []
    
    for i, (u, exact) in enumerate(zip(u_all, exact_all)):
        if u.shape != (min_rows, min_cols):
            u_adjusted = u[:min_rows, :min_cols]
            exact_adjusted = exact[:min_rows, :min_cols]
            u_all_adjusted.append(u_adjusted)
            exact_all_adjusted.append(exact_adjusted)
            print(f"Adjusted array {i} from {u.shape} to {u_adjusted.shape}")
        else:
            u_all_adjusted.append(u)
            exact_all_adjusted.append(exact)
    
    u_all = u_all_adjusted
    exact_all = exact_all_adjusted

# 拼接预测数据和真实数据
u_combined = np.concatenate(u_all, axis=1)
exact_combined = np.concatenate(exact_all, axis=1)
print(f"Combined predicted shape: {u_combined.shape}")
print(f"Combined exact shape: {exact_combined.shape}")

# 保存数据
save_path = os.path.join(py_path, 'combined_data.mat')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
scipy.io.savemat(save_path, {'u': u_combined, 'exact': exact_combined})

# 根据实际数据大小创建网格
x = torch.linspace(0, 2 * torch.pi, u_combined.shape[0])
t = torch.linspace(0, 100, u_combined.shape[1])
X, T = torch.meshgrid(x, t, indexing='ij')
X_cpu = X.cpu().numpy()
T_cpu = T.cpu().numpy()

from matplotlib.ticker import FuncFormatter

def two_decimal(x, pos):
    if x == 0:
        return '0'
    else:
        return f'{x:.2f}'

# 绘制二维图
plt.figure(figsize=(10, 6))
plt.pcolormesh(T_cpu, X_cpu, exact_combined, shading='auto', cmap='rainbow', rasterized=True)
cb = plt.colorbar(ticks=[-1, 0, 1], shrink=0.8, aspect=20)
cb.ax.tick_params(labelsize=30)
plt.xlabel('$t$', fontsize=30)
plt.ylabel('$x$', fontsize=30)
plt.title('Exact', fontsize=35)
plt.tick_params(axis='both', labelsize=28) 
plt.xticks([0, 50, 100])
plt.yticks([0, 3, 6]) 
save_path = os.path.join(py_path, 'all_real_solution.pdf')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.1)


# 绘制二维图
plt.figure(figsize=(10, 6))
plt.pcolormesh(T_cpu, X_cpu, u_combined, shading='auto', cmap='rainbow', rasterized=True)
plt.clim(-1, 1)
cb = plt.colorbar(ticks=[-1, 0, 1], shrink=0.8, aspect=20)
cb.ax.tick_params(labelsize=30)
plt.xlabel('$t$', fontsize=30)
plt.ylabel('$x$', fontsize=30)
plt.title('Ours', fontsize=35)
plt.tick_params(axis='both', labelsize=28) 
plt.xticks([0, 50, 100])
plt.yticks([0, 3, 6]) 
# save_path = os.path.join(py_path, 'all_predicted_solution.pdf')
# os.makedirs(os.path.dirname(save_path), exist_ok=True)
# plt.savefig(save_path, dpi=600, bbox_inches='tight') 
save_path = os.path.join(py_path, 'all_predicted_solution.pdf')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
# plt.show()

# 画出绝对误差图
abs_error = np.abs(exact_combined - u_combined)
err_max = abs_error.max()
ticks = np.linspace(0, err_max, 3)

plt.figure(figsize=(10, 6))
plt.pcolormesh(T_cpu, X_cpu, abs_error, shading='auto', cmap='rainbow', vmin=0, vmax=err_max, rasterized=True)
# cb = plt.colorbar(ticks=ticks)
cb = plt.colorbar(ticks=ticks, shrink=0.8, aspect=20)
cb.ax.yaxis.set_major_formatter(FuncFormatter(two_decimal))
cb.ax.tick_params(labelsize=30)
plt.xlabel('$t$', fontsize=30)
plt.ylabel('$x$', fontsize=30)
plt.title('Absolute Error', fontsize=35)
plt.tick_params(axis='both', labelsize=28) 
plt.xticks([0, 50, 100])
plt.yticks([0, 3, 6]) 
# save_path = os.path.join(py_path, 'all_abs_error_1.pdf')
# os.makedirs(os.path.dirname(save_path), exist_ok=True)
# plt.savefig(save_path, dpi=600, bbox_inches='tight') 
save_path = os.path.join(py_path, 'all_abs_error_1.pdf')
os.makedirs(os.path.dirname(save_path), exist_ok=True)
plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
# plt.show()

# 计算误差
exact_tensor = torch.tensor(exact_combined)
u_combined_tensor = torch.tensor(u_combined)

L2_error = torch.norm(exact_tensor - u_combined_tensor, p=2) / torch.norm(exact_tensor, p=2)
absolute_error = torch.mean(torch.abs(exact_tensor - u_combined_tensor))

print('预测数据相对误差: %e' % L2_error.item())
print('预测数据绝对误差: %e' % absolute_error.item())

output_file = os.path.join(py_path, "logs", "all_solution_error.txt")
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file, "w") as file:
    file.write('相对误差: %e\n' % L2_error.item())
    file.write('绝对误差: %e\n' % absolute_error.item())