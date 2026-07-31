'''
图1：两个区间的第一层的饱和比例折线对比，最直接回答我们的核心问题
图2：选定快照下第0号神经元的三维曲面
图3：热力图，横轴是快照、纵轴是神经元编号，颜色表示该神经元在该快照下的饱和比例，可以看出哪些神经元始终饱和、哪些随训练发生了变化
图4：均值随epoch的变化，8层各一条线，对比两个区间，左右两个子图分别对应 t∈[140,150]和 t′∈[0,10]
图5：方差随epoch的变化，8层各一条线，对比两个区间，左右两个子图分别对应 t∈[140,150]和 t′∈[0,10]
'''
import numpy as np
import matplotlib.pyplot as plt
import os
import re

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"       # t ∈ [0, 10]
PATH_LARGE = script_dir + "/results/snapshots.npz"    # t ∈ [140, 150]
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

# 图1：饱和比例折线图对比
fig, ax = plt.subplots(figsize=(10, 4))
x_ticks = range(len(labels_small))
ax.plot(x_ticks, sat_small, marker='o', linewidth=1.5, markersize=4, label=r"$t' \in [0, 10]$")
ax.plot(x_ticks, sat_large, marker='s', linewidth=1.5, markersize=4, label=r"$t \in [140, 150]$")
ax.set_xticks(x_ticks)
adam_len = 21
offset = 20000  # Adam结束点
labels_small_1 = []
for x in x_ticks:
    if x < adam_len:
        labels_small_1.append(str(x * 1000))
    else:
        labels_small_1.append(str(offset + (x - adam_len + 1) * 1000))
ax.set_xticklabels(labels_small_1, rotation=0, ha='center', fontsize=7)
ax.set_ylabel("Saturation ratio")
ax.set_xlabel("iteration")
# ax.set_title(f"Saturation Ratio")
ax.legend(loc='lower left', frameon=False, fontsize=9)
ax.axvline(x=20, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/saturation_ratio_compare.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("图1已保存: saturation_ratio_compare.pdf")

# 图2：某一快照下第0号神经元的三维曲面
def plot_surface(activations, x_probe, t_probe, labels, neuron_idx=0,
                snapshot_idx=0, title_prefix="", save_path="surface.pdf",
                xticks=None, yticks=None, zticks=None):
    act_neuron = activations[snapshot_idx, :, :, LAYER_IDX, neuron_idx]  # 第0层，(100, 100)
    X, T = np.meshgrid(x_probe, t_probe, indexing='ij')

    fig = plt.figure(figsize=(7, 5))

    ax = fig.add_subplot(111, projection='3d')
    # ax.grid(False)
    surf = ax.plot_surface(X, T, act_neuron, cmap='rainbow', vmin=-1, vmax=1)
    
    # 自定义刻度
    if xticks is not None:
        ax.set_xticks(xticks)
    if yticks is not None:
        ax.set_yticks(yticks)
    if zticks is not None:
        ax.set_zticks(zticks)
    ax.view_init(elev=20, azim=-120)
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_zlabel("Activation")
    ax.set_title(f"{title_prefix} | {labels[snapshot_idx]} | neuron {neuron_idx}")
    # cbar = fig.colorbar(surf, ax=ax, shrink=0.5, label="tanh output", location='right')
    # cbar.set_ticks([-1, 0, 1])   # 只显示 -1, 0, 1 刻度
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# 各画 epoch=0 和最后一个 Adam 快照（epoch=20000，index=20）
for snap_idx, snap_name in [(0, "epoch0"), (20, "epoch20000")]:
    plot_surface(act_small, x_small, t_small, labels_small,
                neuron_idx=0, snapshot_idx=snap_idx,
                title_prefix=r"$t'\in[0,10]$",
                save_path=f"{RESULTS_DIR}/surface_small_{snap_name}.pdf",
                xticks=[0, 3, 6], yticks=[0, 5, 10],
                zticks=[-1, 0, 1])          # 添加这一行

    plot_surface(act_large, x_large, t_large, labels_large,
                neuron_idx=0, snapshot_idx=snap_idx,
                title_prefix=r"$t\in[140,150]$",
                save_path=f"{RESULTS_DIR}/surface_large_{snap_name}.pdf",
                xticks=[0, 3, 6], yticks=[140, 145, 150],
                zticks=[-1, 0, 1])          # 添加这一行

print("图2已保存: surface_*.pdf")

# 图3：所有快照的饱和比例热力图, 每格表示当前epoch该神经元在全部10000个格点上的饱和比例。
adam_len = 21
offset = 20000
# 获取快照数量
n_snapshots = act_small.shape[0]

# 生成所有标签
labels_small_1 = []
for x in range(n_snapshots):
    if x < adam_len:
        labels_small_1.append(str(x * 1000))
    else:
        labels_small_1.append(str(offset + (x - adam_len + 1) * 1000))

# 筛选需要显示的刻度（能被 2000 整除）
tick_indices = []
tick_labels = []
for i, lab in enumerate(labels_small_1):
    val = int(lab)
    if val % 2000 == 0:
        tick_indices.append(i)
        tick_labels.append(lab)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, activations, title in [
    (axes[0], act_large, r"$t \in [140, 150]$"),
    (axes[1], act_small, r"$t' \in [0, 10]$"),
]:
    # 计算每个快照、每个神经元的饱和比例
    sat_per_neuron = np.mean(np.abs(activations[:, :, :, LAYER_IDX, :]) > THRESHOLD, axis=(1, 2))  # (23, 60)
    im = ax.imshow(sat_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
    
    ax.set_yticks(range(0, 60, 10))
    ax.set_yticklabels(range(0, 60, 10), fontsize=8)
    
    # 设置 x 轴刻度为筛选后的索引和标签
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
    
    ax.set_ylabel("Neuron")
    ax.set_xlabel("iteration")
    ax.set_title(title)
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_ticks([0, 0.5, 1])  

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/saturation_heatmap.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("图3已保存: saturation_heatmap.pdf")

# 图4&5：指定层所有神经元激活值的均值和方差随epoch的变化
def compute_stats(activations, layer_idx):
    act_layer = activations[:, :, :, layer_idx, :]   # (23, 100, 100, 60)
    act_flat = act_layer.reshape(act_layer.shape[0], -1)  # (23, 6000)
    mean = np.mean(act_flat, axis=1)  # (23,)
    var  = np.var(act_flat,  axis=1)  # (23,)
    return mean, var

mean_large, var_large = compute_stats(act_large, LAYER_IDX)
mean_small, var_small = compute_stats(act_small, LAYER_IDX)

for stat_large, stat_small, ylabel, fname, title in [
    (mean_large, mean_small, "Mean tanh output",        "mean_compare.pdf",  "Activation mean"),
    (var_large,  var_small,  "Variance of tanh output", "var_compare.pdf",   "Activation variance"),
]:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_ticks, stat_large, marker='o', markersize=3, linewidth=1.5,
            label=r"$t \in [140, 150]$")
    ax.plot(x_ticks, stat_small, marker='s', markersize=3, linewidth=1.5,
            label=r"$t' \in [0, 10]$")
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.axvline(x=20, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{fname}", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {fname}")

# 图6：均值±标准差带状图
def compute_mean_std(activations, layer_idx):
    act_layer = activations[:, :, :, layer_idx, :]   # (23, 100, 100, 60)
    act_flat = act_layer.reshape(act_layer.shape[0], -1)  # (23, 6000)
    mean = np.mean(act_flat, axis=1)  # (23,)
    std  = np.std(act_flat,  axis=1)  # (23,)
    return mean, std

mean_large, std_large = compute_mean_std(act_large, LAYER_IDX)
mean_small, std_small = compute_mean_std(act_small, LAYER_IDX)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(x_ticks, mean_large, color='gold', linewidth=1.5, label=r"$t \in [140, 150]$")
ax.fill_between(x_ticks, mean_large - std_large, mean_large + std_large,
                color='gold', alpha=0.3)
ax.plot(x_ticks, mean_small, color='black', linewidth=1.5, label=r"$t' \in [0, 10]$")
ax.fill_between(x_ticks, mean_small - std_small, mean_small + std_small,
                color='gray', alpha=0.3)
ax.set_xticks(tick_indices)
ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
ax.set_xlabel("Iteration")
ax.set_ylabel("Activation")
ax.axvline(x=20, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/mean_std_compare.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("图6已保存: mean_std_compare.pdf")