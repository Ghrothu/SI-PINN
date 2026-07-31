'''
图1：两个区间的第一层的饱和比例折线对比，最直接回答我们的核心问题
图2：选定快照下第9号神经元激活值随 t 变化的折线图（ODE 只有一维 t，不再是3D曲面）
图3：热力图，横轴是epoch、纵轴是神经元编号，颜色表示该神经元在该快照下在全部N_probe个探针点上的饱和比例
图4&5：所有层所有神经元激活值的均值和方差随epoch的变化
图6：均值±标准差带状图
图7：真实解 | 标准PINN预测解 | SI-PINN预测解（映射回真实时间后）折线对比
图8：每个神经元激活值绝对值均值随迭代变化的热力图

注：本脚本已从二维PDE（u(x,t)）的探针数据格式适配为一维ODE（u(t)）：
    activations 形状从 (n_snap, 100, 100, 8, 60) 变为 (n_snap, N_probe, 8, 60)，
    不再有 x_probe 这一维。
'''
import numpy as np
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"    # t' ∈ [0, 10]（局部坐标，SI-PINN）
PATH_LARGE = script_dir + "/results/snapshots.npz"             # t ∈ [90, 100]（真实坐标，标准PINN）
RESULTS_DIR = script_dir + "/images"
THRESHOLD = 0.99
LAYER_IDX = 0
T_OFFSET = 90.0   # 必须和训练脚本里的坐标偏移量一致，用于把局部坐标 t' 换算回真实时间 t = t' + T_OFFSET
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["t_probe"]

def compute_saturation(activations, threshold):
    act_layer1 = activations[:, :, LAYER_IDX, :]                # (n_snap, N_probe, 60)
    return np.mean(np.abs(act_layer1) > threshold, axis=(1, 2)) # (n_snap,)

# 读取数据
act_small, labels_small, t_small = load_snapshots(PATH_SMALL)
act_large, labels_large, t_large = load_snapshots(PATH_LARGE)

sat_small = compute_saturation(act_small, THRESHOLD)
sat_large = compute_saturation(act_large, THRESHOLD)

x_ticks = range(len(labels_small))

# 图3：所有快照的饱和比例热力图
adam_len = 21
offset = 20000
n_snapshots = act_small.shape[0]

labels_small_1 = []
for x in range(n_snapshots):
    if x < adam_len:
        labels_small_1.append(str(x * 1000))
    else:
        labels_small_1.append(str(offset + (x - adam_len + 1) * 1000))

tick_indices = [0, 5, 10, 15, 20, 25]   # 对应索引 0,5,10,15,20,25
tick_indices_mean = [0,  10, 20]
tick_labels = ['0', '5000', '10000', '15000', '20000', '25000']
tick_labels_mean = ['0', '10000', '20000']

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, activations, title in [
    (axes[0], act_large, r"The standard PINN"),
    (axes[1], act_small, r"SI-PINN"),
]:
    sat_per_neuron = np.mean(np.abs(activations[:, :, LAYER_IDX, :]) > THRESHOLD, axis=1)  # (n_snap, 60)
    im = ax.imshow(sat_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
    ax.axhline(y=5, color='black', linestyle='--', linewidth=1.5, alpha=0.8)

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

# 图7：真实解 | 标准PINN预测解 | SI-PINN预测解（映射回真实时间）折线对比
# 注：SI-PINN 是在局部坐标 t' ∈ [0,10] 上用 linspace(t_min,t_max,1000) 采样评估的，
# 标准PINN 是在真实坐标 t ∈ [90,100] 上用同样点数的 linspace 采样评估的，
# 两者逐点一一对应（第 i 个点满足 t'_i + T_OFFSET == t_i），所以可以直接复用
# t_plot_large 作为横轴，不需要单独保存 SI-PINN 的 t 网格。
u_exact      = np.load(os.path.join(os.path.dirname(PATH_LARGE), "u_exact.npy"))
u_pred_large = np.load(os.path.join(os.path.dirname(PATH_LARGE), "u_pred.npy"))
u_pred_small = np.load(os.path.join(os.path.dirname(PATH_SMALL), "u_pred_si.npy"))
t_plot_large = np.load(os.path.join(os.path.dirname(PATH_LARGE), "t_plot.npy"))

fig, ax = plt.subplots(1, 1, figsize=(6, 4.5))  # 改为单子图

# 解对比
ax.plot(t_plot_large, u_exact,      label="Exact",             linewidth=2,   color='red',   linestyle='-')
ax.plot(t_plot_large, u_pred_large, label="The standard PINN", linewidth=1.5, color='black', linestyle='--')
ax.plot(t_plot_large, u_pred_small, label="SI-PINN",           linewidth=1.5, color='green', linestyle='--')
ax.set_xlabel("$t$")
ax.set_ylabel("$u$")
ax.set_xticks([90, 95, 100])
ax.legend(loc='best', fontsize=9, frameon=False)
# ax.set_title("Solution comparison")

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
#     mean_per_neuron = np.mean(np.abs(activations[:, :, LAYER_IDX, :]), axis=1)  # (n_snap, 60)
#     mean_stats[title] = mean_per_neuron

#     im = ax.imshow(mean_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
#     # ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)

#     ax.set_yticks([0, 30, 59])
#     ax.set_yticklabels(['0', '30', '59'], fontsize=8)

#     ax.set_xticks(tick_indices)
#     ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)

#     ax.set_ylabel("Neuron")
#     ax.set_xlabel("Iteration")
#     ax.set_title(title)
#     cbar = plt.colorbar(im, ax=ax, shrink=0.8)
#     cbar.set_ticks([0, 0.5, 1.0])

# plt.tight_layout()
# plt.savefig(f"{RESULTS_DIR}/mean_heatmap.pdf", dpi=600, bbox_inches='tight')
# plt.savefig(f"{RESULTS_DIR}/mean_heatmap.png", dpi=600, bbox_inches='tight')
# plt.close()
# print("均值热力图已保存: mean_heatmap.pdf")

# # 终端输出 μ 均值
# for title, mean_per_neuron in mean_stats.items():
#     overall_mean = np.mean(mean_per_neuron)
#     print(f"[{title}] μ 全局均值: {overall_mean:.4f}")

# # 图8：每个神经元激活值绝对值均值随迭代变化的热力图
# fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# mean_stats = {}  # 用于存储两个方法的均值

# for ax, activations, title in [
#     (axes[0], act_large, r"The standard PINN"),
#     (axes[1], act_small, r"SI-PINN"),
# ]:
#     # 对100x100个输入点求绝对值均值 → (23, 60)
#     mean_per_neuron = np.mean(np.abs(activations[:, :, LAYER_IDX, :]), axis=1)  # (n_snap, 60)
#     mean_stats[title] = mean_per_neuron

#     im = ax.imshow(mean_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
#     # 标记第10个神经元（索引9）
#     # ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)

#     # 设置坐标轴刻度和标签
#     ax.set_yticks([0, 30, 59])
#     ax.set_yticklabels(['0', '30', '59'])
#     ax.set_xticks(tick_indices_mean)
#     ax.set_xticklabels(tick_labels_mean, rotation=0, ha='center')

#     # 统一设置刻度标签字体大小
#     ax.tick_params(axis='both', labelsize=14)

#     # 轴标签和标
#     ax.set_ylabel("Neuron", fontsize=16)
#     ax.set_xlabel("Iteration", fontsize=16)
#     ax.set_title(title, fontsize=20)

#     # 创建 colorbar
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
    mean_per_neuron = np.mean(np.abs(activations[:, :, LAYER_IDX, :]), axis=1)  # (n_snap, 60)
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