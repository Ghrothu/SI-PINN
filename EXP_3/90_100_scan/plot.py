'''
图1：两个区间的第一层的饱和比例折线对比，最直接回答我们的核心问题
图2：选定快照下第0号神经元的三维曲面
图3：热力图，横轴是epoch、纵轴是神经元编号，颜色表示该神经元在该快照下在全部10000个格点上的饱和比例，可以看出哪些神经元始终饱和、哪些随训练发生了变化
图4&5：所有层所有神经元激活值的均值和方差随epoch的变化

图7：真实解 | t∈[90,100]预测解 | t'∈[0,10]预测解 三图对比
'''
import numpy as np
import matplotlib.pyplot as plt
import os
import re

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"       # t' ∈ [0, 10]
PATH_LARGE = script_dir + "/results/snapshots.npz"    # t ∈ [90, 100]
RESULTS_DIR = script_dir + "/images"
THRESHOLD = 0.99
# 绘制层
LAYER_IDX = 0
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["x_probe"], data["t_probe"]

def compute_saturation(activations, threshold):
    act_layer1 = activations[:, :, :, LAYER_IDX, :]
    # activations: (23, 100, 100, 8, 60)
    return np.mean(np.abs(act_layer1) > threshold, axis=(1, 2, 3)) # (23,)

# 读取数据
act_small, labels_small, x_small, t_small = load_snapshots(PATH_SMALL)
act_large, labels_large, x_large, t_large = load_snapshots(PATH_LARGE)

sat_small = compute_saturation(act_small, THRESHOLD)
sat_large = compute_saturation(act_large, THRESHOLD)

x_ticks = range(len(labels_small))

# 图3：所有快照的饱和比例热力图, 每格表示当前epoch该神经元在全部10000个格点上的饱和比例。
adam_len = 21
offset = 20000
n_snapshots = act_small.shape[0]

labels_small_1 = []
for x in range(n_snapshots):
    if x < adam_len:
        labels_small_1.append(str(x * 1000))
    else:
        labels_small_1.append(str(offset + (x - adam_len + 1) * 1000))

tick_indices = [0, 5, 10, 15, 20, 25, 30, 35]   # 对应索引 0,5,10,15,20,25
tick_indices_mean = [0,  10, 20, 30]
tick_labels = ['0', '5000', '10000', '15000', '20000', '25000', '30000', '35000']
tick_labels_mean = ['0', '10000', '20000', '30000']


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, activations, title in [
    (axes[0], act_large, r"The standard PINN"),
    (axes[1], act_small, r"SI-PINN"),
]:
    sat_per_neuron = np.mean(np.abs(activations[:, :, :, LAYER_IDX, :]) > THRESHOLD, axis=(1, 2))
    im = ax.imshow(sat_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
    # 标记第10个神经元（索引9）
    ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
    
    ax.set_yticks([0, 30, 59])
    ax.set_yticklabels(['0', '30', '59'], fontsize=8)
    
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
    
    ax.set_ylabel("Neuron")
    ax.set_xlabel("iteration")
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_ticks([0, 0.5, 1])

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/saturation_heatmap.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/saturation_heatmap.png", dpi=600, bbox_inches='tight')
plt.close()
print("图3已保存: saturation_heatmap.pdf")

'''
图7：真实解 | 标准PINN预测解 | SI-PINN预测解 三图对比
'''

u_exact  = np.load(os.path.join(os.path.dirname(PATH_LARGE), "u_exact.npy"))        # (100, 100)
u_pred_large = np.load(os.path.join(os.path.dirname(PATH_LARGE), "u_pred.npy"))     # (100, 100)
u_pred_small = np.load(os.path.join(os.path.dirname(PATH_SMALL), "u_pred_si.npy"))  # (100, 100)
x_plot = np.load(os.path.join(os.path.dirname(PATH_LARGE), "x_plot.npy"))
t_plot = np.load(os.path.join(os.path.dirname(PATH_LARGE), "t_plot.npy"))

T_plot, X_plot = np.meshgrid(t_plot, x_plot)

# 计算逐点绝对误差（仅用于打印指标，不再作图）
err_large = np.abs(u_exact - u_pred_large)
err_small = np.abs(u_exact - u_pred_small)

# 打印数值指标，可直接写入论文正文
l2_large = np.linalg.norm(err_large) / np.linalg.norm(u_exact)
l2_small = np.linalg.norm(err_small) / np.linalg.norm(u_exact)
print(f"Standard PINN: relative L2 error = {l2_large:.4e}, max error = {err_large.max():.4e}")
print(f"SI-PINN:       relative L2 error = {l2_small:.4e}, max error = {err_small.max():.4e}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 三张图都展示解本身，统一colorbar范围，便于直接对比
panels = [
    (u_exact,      "Exact",              'seismic', 0, 1.0, [0, 0.5, 1], ['0', '0.5', '1']),
    (u_pred_large, "The standard PINN",  'seismic', 0, 1.0, [0, 0.5, 1], ['0', '0.5', '1']),
    (u_pred_small, "SI-PINN",            'seismic', 0, 1.0, [0, 0.5, 1], ['0', '0.5', '1']),
]

for ax, (u, title, cmap, vmin, vmax, ticks, ticklabels) in zip(axes, panels):
    im = ax.pcolormesh(T_plot, X_plot, u, shading="auto", cmap=cmap,
                        vmin=vmin, vmax=vmax)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, aspect=20, ticks=ticks)
    cb.ax.set_yticklabels(ticklabels)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x$")
    ax.set_title(title)
    ax.set_xticks([90, 95, 100])
    ax.set_yticks([0, 2.5, 5])
    ax.set_yticklabels(['0', '2.5', '5'])

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/solution_compare.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/solution_compare.png", dpi=600, bbox_inches='tight')
plt.close()
print("图7已保存: solution_compare.pdf")

# # 图8：每个神经元激活值绝对值均值随迭代变化的热力图
# fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# mean_stats = {}  # 用于存储两个方法的均值

# for ax, activations, title in [
#     (axes[0], act_large, r"The standard PINN"),
#     (axes[1], act_small, r"SI-PINN"),
# ]:
#     # 对100x100个输入点求绝对值均值 → (23, 60)
#     mean_per_neuron = np.mean(np.abs(activations[:, :, :, LAYER_IDX, :]), axis=(1, 2))
#     mean_stats[title] = mean_per_neuron  # 保存结果

#     im = ax.imshow(mean_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
#     # 标记第10个神经元（索引9）
#     # ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)

#     ax.set_yticks([0, 30, 59])
#     ax.set_yticklabels(['0', '30', '59'], fontsize=8)
#     ax.set_xticks(tick_indices_mean)
#     ax.set_xticklabels(tick_labels_mean, rotation=0, ha='center')
#     # 统一设置刻度标签字体大小
#     ax.tick_params(axis='both', labelsize=14)
    
#     ax.set_ylabel("Neuron", fontsize=16)
#     ax.set_xlabel("Iteration", fontsize=16)
#     ax.set_title(title, fontsize=20)
    
#     cbar = plt.colorbar(im, ax=ax, shrink=0.8)
#     cbar.ax.tick_params(labelsize=14)
#     cbar.set_ticks([0, 0.5, 1.0])
#     cbar.set_ticklabels(['0','0.5','1'])

# plt.tight_layout()
# plt.savefig(f"{RESULTS_DIR}/mean_heatmap.pdf", dpi=600, bbox_inches='tight')
# plt.savefig(f"{RESULTS_DIR}/mean_heatmap.png", dpi=600, bbox_inches='tight')
# plt.close()
# print("均值热力图已保存: mean_heatmap.pdf")

# # 终端输出 μ 均值
# for title, mean_per_neuron in mean_stats.items():
#     overall_mean = np.mean(mean_per_neuron)
#     print(f"[{title}] μ 全局均值: {overall_mean:.4f}")


# 图8：每个神经元激活值绝对值均值随迭代变化的热力图
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

mean_stats = {}  # 用于存储两个方法的均值

for ax, activations, title in [
    (axes[0], act_large, r"The standard PINN"),
    (axes[1], act_small, r"SI-PINN"),
]:
    # 对100x100个输入点求绝对值均值 → (23, 60)
    mean_per_neuron = np.mean(np.abs(activations[:, :, :, LAYER_IDX, :]), axis=(1, 2))
    mean_stats[title] = mean_per_neuron  # 保存结果

    im = ax.imshow(mean_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
    # 标记第10个神经元（索引9）
    # ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)

    ax.set_yticks([0, 30, 59])
    ax.set_yticklabels(['0', '30', '59'], fontsize=12)

    ax.set_xticks(tick_indices_mean)
    ax.set_xticklabels(tick_labels_mean, rotation=0, ha='center', fontsize=12)

    ax.set_ylabel("Neuron", fontsize=14)
    ax.set_xlabel("Iteration", fontsize=14)
    ax.set_title(title, fontsize=14)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_ticks([0, 0.5, 1.0])
    cbar.set_ticklabels(['0', '0.5', '1'])
    cbar.ax.tick_params(labelsize=14)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/mean_heatmap.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/mean_heatmap.png", dpi=600, bbox_inches='tight')
plt.close()
print("均值热力图已保存: mean_heatmap.pdf")

# 终端输出 μ 均值
for title, mean_per_neuron in mean_stats.items():
    overall_mean = np.mean(mean_per_neuron)
    print(f"[{title}] μ 全局均值: {overall_mean:.4f}")