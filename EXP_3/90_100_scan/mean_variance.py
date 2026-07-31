'''
绝对值折线方差（两子图：均值 + 方差）
'''

import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams['font.size'] = 14
script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"  
PATH_LARGE = script_dir + "/results/snapshots.npz"           
RESULTS_DIR = script_dir + "/images"
LAYER_IDX = 0
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["x_probe"], data["t_probe"]

# 读取数据
act_small, labels_small, x_small, t_small = load_snapshots(PATH_SMALL)
act_large, labels_large, x_large, t_large = load_snapshots(PATH_LARGE)

# 准备横轴刻度
n_snapshots = act_small.shape[0]
adam_len = 21
offset = 20000
labels_small_1 = []
for x in range(n_snapshots):
    if x < adam_len:
        labels_small_1.append(str(x * 1000))
    else:
        labels_small_1.append(str(offset + (x - adam_len + 1) * 1000))

tick_indices = [0, 5, 10, 15, 20, 25]
tick_labels = ['0', '5000', '10000', '15000', '20000', '25000']

x_ticks = range(n_snapshots)

# 计算绝对值均值和方差
# def compute_stats(activations):
#     act_flat = np.abs(activations).reshape(activations.shape[0], -1)
#     mean = np.mean(act_flat, axis=1)
#     var  = np.var(act_flat,  axis=1)
#     return mean, var

def compute_stats(activations):
    act_neuron = activations[:, :, :, LAYER_IDX, 5]      # (23, 100, 100)
    act_flat = np.abs(act_neuron).reshape(act_neuron.shape[0], -1)  # (23, 10000)
    mean = np.mean(act_flat, axis=1)  # (23,)
    var  = np.var(act_flat,  axis=1)  # (23,)
    return mean, var

mean_large, var_large = compute_stats(act_large)
mean_small, var_small = compute_stats(act_small)

# ---------- 创建两行子图（均值 + 方差）----------
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

# ---- 子图1：均值对比 ----
ax = axes[0]
ax.plot(x_ticks, mean_large, marker='o', markersize=3, linewidth=1.5, color='red',
        label=r"The standard PINN")
ax.plot(x_ticks, mean_small, marker='s', markersize=3, linewidth=1.5, color='black',
        label=r"SI-PINN")
ax.set_ylabel("$μ$")
ax.axvline(x=20, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.legend(frameon=False, fontsize=12, loc='lower left')

# ===== 修改：均值 y 轴范围 0~1，刻度只显示 0, 0.5, 1.0 =====
ax.set_ylim(0, 1.2)
ax.set_yticks([0, 0.5, 1.0, 1.2])
ax.set_yticklabels(['0', '0.5', '1',''])

# ---- 子图2：方差对比 ----
ax = axes[1]
ax.plot(x_ticks, var_large, marker='o', markersize=3, linewidth=1.5, color='red')
ax.plot(x_ticks, var_small, marker='s', markersize=3, linewidth=1.5, color='black')
ax.set_xlabel("Iteration")
ax.set_ylabel(r'$s^2$')
ax.axvline(x=20, color='gray', linestyle='--', linewidth=1, alpha=0.7)

# 设置 y 轴底部为 0，并只显示 3 个均匀刻度
ax.set_ylim(bottom=0)
y_max = ax.get_ylim()[1]
ax.set_ylim(-0.005, y_max)        # 设置范围
ticks = [0, 0.05, 0.10]         # 想要的刻度位置（从0开始）
ax.set_yticks(ticks)
ax.set_yticklabels(['0', '0.05', '0.10'])

# ---- 统一设置x轴刻度（只在最下面子图显示标签） ----
axes[-1].set_xticks(tick_indices)
axes[-1].set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)

# 隐藏上面子图的x轴刻度标签
axes[0].set_xticks(tick_indices)
axes[0].tick_params(labelbottom=False)
axes[1].tick_params(axis='both', labelsize=12)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/stats_combined.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/stats_combined.png", dpi=600, bbox_inches='tight')
plt.close()
print("已保存两子图: stats_combined.pdf")