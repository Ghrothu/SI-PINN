'''
PT-PINN 正式训练步（[0, T_END]）激活值饱和分析

图1：第一层饱和比例折线图
图2：选定快照下第9号神经元激活值随 t 变化的折线图
图3：饱和比例热力图（横轴epoch，纵轴神经元编号）
图4&5：所有层所有神经元激活值的均值和方差随epoch的变化
图6：均值±标准差带状图
图7：真实解 | PT-PINN预测解 折线对比（数据来自 verify_data/verify_PT_PINN.mat）
图8：每个神经元激活值绝对值均值随迭代变化的热力图

注：这是单一数据集版本（只画PT-PINN自己），不做方法间对比。
    探针覆盖 PT-PINN 正式训练步的完整定义域 [0, T_END]，不再局限于 [90,100]。
'''
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH = script_dir + "/results/snapshots.npz"
VERIFY_MAT = script_dir + "/verify_data/verify_PT_PINN.mat"
RESULTS_DIR = script_dir + "/images"
THRESHOLD = 0.99
LAYER_IDX = 0
os.makedirs(RESULTS_DIR, exist_ok=True)

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["t_probe"]

def compute_saturation(activations, threshold):
    act_layer1 = activations[:, :, LAYER_IDX, :]                # (n_snap, N_probe, 60)
    return np.mean(np.abs(act_layer1) > threshold, axis=(1, 2)) # (n_snap,)

# 读取数据
act, labels, t_probe = load_snapshots(PATH)
n_snapshots = act.shape[0]

sat = compute_saturation(act, THRESHOLD)
x_ticks = range(n_snapshots)

# 横轴刻度：Adam 阶段每1000个epoch一个快照(含末尾补记)，L-BFGS 阶段每1000步一个快照
adam_len = 21     # Adam_0, Adam_1000, ..., Adam_20000 共21个
offset = 20000
labels_1 = []
for x in range(n_snapshots):
    if x < adam_len:
        labels_1.append(str(x * 1000))
    else:
        labels_1.append(str(offset + (x - adam_len + 1) * 1000))

tick_indices = [0, 5, 10, 15, 20, 25]
tick_indices = [i for i in tick_indices if i < n_snapshots]
tick_labels = [labels_1[i] for i in tick_indices]

# 图1：饱和比例折线图
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(x_ticks, sat, marker='o', linewidth=1.5, markersize=4, color='black', label="PT-PINN")
ax.set_xticks(tick_indices)
ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
ax.set_ylabel("Saturation ratio")
ax.set_xlabel("iteration")
ax.legend(loc='lower left', frameon=False, fontsize=9)
ax.axvline(x=adam_len - 1, color='gray', linestyle='--', linewidth=1, alpha=0.7)  # Adam→LBFGS 切换点
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/saturation_ratio.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("图1已保存: saturation_ratio.pdf")

# 图2：某一快照下第9号神经元激活值随 t 变化的折线图
def plot_activation_curve(activations, t_probe, labels, neuron_idx=9,
                        snapshot_idx=0, save_path="activation.pdf"):
    act_neuron = activations[snapshot_idx, :, LAYER_IDX, neuron_idx]  # (N_probe,)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t_probe, act_neuron, linewidth=2)
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("t")
    ax.set_ylabel("Tanh output")
    ax.set_title(f"PT-PINN | {labels[snapshot_idx]} | neuron {neuron_idx}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()

for snap_idx, snap_name in [(0, "epoch0"), (min(adam_len - 1, n_snapshots - 1), "epoch20000"),
                            (n_snapshots - 1, "final")]:
    plot_activation_curve(act, t_probe, labels, neuron_idx=9, snapshot_idx=snap_idx,
                        save_path=f"{RESULTS_DIR}/activation_{snap_name}.pdf")
print("图2已保存: activation_*.pdf")

# 图3：饱和比例热力图（横轴 epoch，纵轴神经元编号）
sat_per_neuron = np.mean(np.abs(act[:, :, LAYER_IDX, :]) > THRESHOLD, axis=1)  # (n_snap, 60)

fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(sat_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
ax.set_yticks([0, 30, 59])
ax.set_yticklabels(['0', '30', '59'], fontsize=8)
ax.set_xticks(tick_indices)
ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
ax.set_ylabel("Neuron")
ax.set_xlabel("iteration")
ax.set_title("PT-PINN")
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_ticks([0, 0.5, 1])
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/saturation_heatmap.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/saturation_heatmap.png", dpi=600, bbox_inches='tight')
plt.close()
print("图3已保存: saturation_heatmap.pdf")

# 图4&5：所有层所有神经元激活值的均值和方差随epoch的变化
def compute_stats(activations):
    act_flat = activations.reshape(activations.shape[0], -1)  # (n_snap, N_probe*8*60)
    mean = np.mean(act_flat, axis=1)
    var  = np.var(act_flat,  axis=1)
    return mean, var

mean_all, var_all = compute_stats(act)

for stat, ylabel, fname in [
    (mean_all, "Mean tanh output",        "mean.pdf"),
    (var_all,  "Variance of tanh output", "var.pdf"),
]:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_ticks, stat, marker='o', markersize=3, linewidth=1.5, color='black', label="PT-PINN")
    ax.set_xticks(tick_indices)
    ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.axvline(x=adam_len - 1, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{fname}", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"已保存: {fname}")

# 图6：均值±标准差带状图
def compute_mean_std(activations):
    act_flat = activations.reshape(activations.shape[0], -1)
    mean = np.mean(act_flat, axis=1)
    std  = np.std(act_flat,  axis=1)
    return mean, std

mean_all, std_all = compute_mean_std(act)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(x_ticks, mean_all, color='black', linewidth=1.5, label="PT-PINN")
ax.fill_between(x_ticks, mean_all - std_all, mean_all + std_all, color='gray', alpha=0.3)
ax.set_xticks(tick_indices)
ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
ax.set_xlabel("Iteration")
ax.set_ylabel("Activation")
ax.set_title("Layer 1")
ax.axvline(x=adam_len - 1, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/mean_std.pdf", dpi=300, bbox_inches='tight')
plt.close()
print("图6已保存: mean_std.pdf")

# 图7：真实解 | PT-PINN预测解 折线对比（数据来自训练脚本保存的 verify_PT_PINN.mat）
verify_data = scipy.io.loadmat(VERIFY_MAT)
t_val    = verify_data['t'].flatten()
u_pred   = verify_data['u_pred'].flatten()
u_real   = verify_data['u_real'].flatten()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
ax.plot(t_val, u_real, label="Exact",   linewidth=2)
ax.plot(t_val, u_pred, label="PT-PINN", linewidth=1.5, linestyle="--")
ax.set_xlabel("t")
ax.set_ylabel("u")
ax.legend(loc='best', fontsize=9, frameon=False)
ax.set_title("Solution comparison")

ax = axes[1]
ax.plot(t_val, np.abs(u_pred - u_real), color='green', linewidth=1.5)
ax.set_xlabel("t")
ax.set_ylabel("|Error|")
ax.set_title("Absolute error")

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/solution_compare.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/solution_compare.png", dpi=600, bbox_inches='tight')
plt.close()
print("图7已保存: solution_compare.pdf")

# 图8：每个神经元激活值绝对值均值随迭代变化的热力图
mean_per_neuron = np.mean(np.abs(act[:, :, LAYER_IDX, :]), axis=1)  # (n_snap, 60)

fig, ax = plt.subplots(figsize=(7, 4))
im = ax.imshow(mean_per_neuron.T, aspect='auto', cmap='Reds', vmin=0, vmax=1, origin='lower')
ax.axhline(y=9, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
ax.set_yticks([0, 30, 59])
ax.set_yticklabels(['0', '30', '59'], fontsize=8)
ax.set_xticks(tick_indices)
ax.set_xticklabels(tick_labels, rotation=0, ha='center', fontsize=7)
ax.set_ylabel("Neuron")
ax.set_xlabel("Iteration")
ax.set_title("PT-PINN")
cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_ticks([0, 0.5, 1.0])
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/mean_heatmap.pdf", dpi=600, bbox_inches='tight')
plt.savefig(f"{RESULTS_DIR}/mean_heatmap.png", dpi=600, bbox_inches='tight')
plt.close()
print("均值热力图已保存: mean_heatmap.pdf")

overall_mean = np.mean(mean_per_neuron)
print(f"[PT-PINN] μ 全局均值: {overall_mean:.4f}")