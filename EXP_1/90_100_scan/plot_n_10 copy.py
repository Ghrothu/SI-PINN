'''
单独绘制第10个神经元的三维曲面
'''
import numpy as np
import matplotlib.pyplot as plt
import os
import re
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"       # t ∈ [0, 10]
PATH_LARGE = script_dir + "/results/snapshots.npz"    # t ∈ [90, 100]
RESULTS_DIR = script_dir + "/images"
RES_DIR = script_dir + "/neuron_10"
os.makedirs(RES_DIR, exist_ok=True)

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


# 图2：某一快照下第0号神经元的三维曲面
def plot_surface(activations, x_probe, t_probe, labels, neuron_idx=0,
                snapshot_idx=0, title_prefix="", save_path="surface.pdf",
                xticks=None, yticks=None, zticks=None):
    act_neuron = activations[snapshot_idx, :, :, LAYER_IDX, neuron_idx]  # 第0层，(100, 100)
    X, T = np.meshgrid(x_probe, t_probe, indexing='ij')

    fig = plt.figure(figsize=(7, 7))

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
    # ax.set_zlabel("Tanh output")
    ax.set_title(f"{title_prefix} ")
    # cbar = fig.colorbar(surf, ax=ax, shrink=0.5, label="tanh output", location='right')
    # cbar.set_ticks([-1, 0, 1])   # 只显示 -1, 0, 1 刻度
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()

snap_list = [
    (0,  "epoch0"),
    (5,  "epoch5000"),
    (10, "epoch10000"),
    (15, "epoch15000"),
    (20, "epoch20000"),
    (22, "epoch22000"),
]

neuron_idx = 9
import matplotlib.cm as cm
import matplotlib.colors as mcolors
for snap_idx, snap_name in snap_list:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # 左：Standard PINN
    act_neuron_large = act_large[snap_idx, :, :, LAYER_IDX, neuron_idx]
    X_l, T_l = np.meshgrid(x_large, t_large, indexing='ij')
    cf1 = axes[0].contourf(T_l, X_l, act_neuron_large, levels=50, cmap='rainbow', vmin=-1, vmax=1)
    axes[0].set_xlabel(r"$t$", fontsize=15)
    axes[0].set_ylabel(r"$x$", fontsize=15)
    axes[0].set_xticks([90, 95, 100])
    axes[0].set_yticks([0, 3, 6])
    axes[0].set_title("The standard PINN", fontsize=15)

    # 右：SI-PINN
    act_neuron_small = act_small[snap_idx, :, :, LAYER_IDX, neuron_idx]
    X_s, T_s = np.meshgrid(x_small, t_small, indexing='ij')
    cf2 = axes[1].contourf(T_s, X_s, act_neuron_small, levels=50, cmap='rainbow', vmin=-1, vmax=1)
    axes[1].set_xlabel(r"$t$", fontsize=15)
    axes[1].set_ylabel(r"$x$", fontsize=15)
    axes[1].set_xticks([0, 5, 10])
    axes[1].set_xticklabels(["90", "95", "100"])
    axes[1].set_yticks([0, 3, 6])
    axes[1].set_title("SI-PINN", fontsize=15)

    # 右侧 colorbar，用 ScalarMappable 固定范围 [-1, 1]
    norm = mcolors.Normalize(vmin=-1, vmax=1)
    sm = cm.ScalarMappable(cmap='rainbow', norm=norm)
    sm.set_array([])

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_label(r"$\boldsymbol{a}_1$", fontsize=15)
    cbar.ax.yaxis.get_label().set_usetex(True)

    plt.subplots_adjust(wspace=0.3, right=0.88)
    plt.savefig(os.path.join(RES_DIR, f"contour_n{neuron_idx}_{snap_name}.pdf"),
                dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(RES_DIR, f"contour_n{neuron_idx}_{snap_name}.png"),
                dpi=600, bbox_inches='tight')
    plt.close()
    print(f"已保存: contour_n{neuron_idx}_{snap_name}.png")