'''
单独绘制第10个神经元的三维曲面
'''
import numpy as np
import matplotlib.pyplot as plt
import os
import re

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"       # t ∈ [0, 10]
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
for snap_idx, snap_name in snap_list:
    fig = plt.figure(figsize=(10, 5))

    # 左：t∈[90,100]
    ax1 = fig.add_subplot(121, projection='3d')
    act_neuron_large = act_large[snap_idx, :, :, LAYER_IDX, neuron_idx]
    X_l, T_l = np.meshgrid(x_large, t_large, indexing='ij')
    surf1 = ax1.plot_surface(X_l, T_l, act_neuron_large, cmap='rainbow', vmin=-1, vmax=1)
    ax1.set_xticks([0, 3, 6])
    ax1.set_yticks([90, 95, 100])
    ax1.set_zticks([-1, 0, 1])
    ax1.view_init(elev=20, azim=-120)
    ax1.set_xlabel("x")
    ax1.set_ylabel("t")
    # ax1.set_zlabel("σ")
    ax1.text2D(-0.08, 0.5, "σ", transform=ax1.transAxes, 
        rotation=90, va='center', fontsize=10)
    ax1.set_title(r"Standard PINN")

    # 右：t'∈[0,10]
    ax2 = fig.add_subplot(122, projection='3d')
    act_neuron_small = act_small[snap_idx, :, :, LAYER_IDX, neuron_idx]
    X_s, T_s = np.meshgrid(x_small, t_small, indexing='ij')
    surf2 = ax2.plot_surface(X_s, T_s, act_neuron_small, cmap='rainbow', vmin=-1, vmax=1)
    ax2.set_xticks([0, 3, 6])
    ax2.set_yticks([0, 5, 10])
    ax2.set_zticks([-1, 0, 1])
    ax2.view_init(elev=20, azim=-120)
    ax2.set_xlabel("x")
    ax2.set_ylabel("t")
    ax2.set_zlabel("σ", fontsize=10, labelpad=10)   # 添加 z 轴标签
    ax2.set_title(r"SI-PINN")

    # fig.suptitle(f"Neuron {neuron_idx} | {snap_name}", fontsize=12)
    plt.subplots_adjust(wspace=-0.1)
    plt.tight_layout()
    # plt.savefig(os.path.join(script_dir, f"surface_n{neuron_idx}_{snap_name}.pdf"),
    #             dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(script_dir, f"surface_n{neuron_idx}_{snap_name}.png"),
                dpi=600, bbox_inches='tight')
    plt.close()
    print(f"已保存: surface_n{neuron_idx}_{snap_name}.pdf")
    