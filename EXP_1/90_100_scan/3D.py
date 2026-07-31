'''
全部神经元的三维曲面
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
    ax.set_zlabel("Tanh output")
    ax.set_title(f"{title_prefix} | {labels[snapshot_idx]} | neuron {neuron_idx}")
    # cbar = fig.colorbar(surf, ax=ax, shrink=0.5, label="tanh output", location='right')
    # cbar.set_ticks([-1, 0, 1])   # 只显示 -1, 0, 1 刻度
    plt.tight_layout()
    plt.savefig(save_path, dpi=600, bbox_inches='tight')
    plt.close()

# 各画 epoch=0 和最后一个 Adam 快照（epoch=20000，index=20）
for snap_idx, snap_name in [(0, "epoch0"), (22, "epoch22000")]:
    plot_surface(act_small, x_small, t_small, labels_small,
                neuron_idx=0, snapshot_idx=snap_idx,
                title_prefix=r"$t'\in[0,10]$",
                save_path=f"{RESULTS_DIR}/surface_small_{snap_name}.pdf",
                xticks=[0, 3, 6], yticks=[0, 5, 10],
                zticks=[-1, 0, 1])

    plot_surface(act_large, x_large, t_large, labels_large,
                neuron_idx=0, snapshot_idx=snap_idx,
                title_prefix=r"$t\in[90,100]$",
                save_path=f"{RESULTS_DIR}/surface_large_{snap_name}.pdf",
                xticks=[0, 3, 6], yticks=[90, 95, 100],
                zticks=[-1, 0, 1])

print("图2已保存: surface_*.pdf")

# 图2扩展：第一层所有60个神经元的三维曲面
snap_list = [
    (0,  "epoch0"),
    (5,  "epoch5000"),
    (10, "epoch10000"),
    (15, "epoch15000"),
    (20, "epoch20000"),
    (22, "epoch22000"),
]

for neuron_idx in range(60):
    neuron_dir = os.path.join(RESULTS_DIR, f"{neuron_idx}")
    os.makedirs(neuron_dir, exist_ok=True)

    for snap_idx, snap_name in snap_list:
        plot_surface(act_small, x_small, t_small, labels_small,
                    neuron_idx=neuron_idx, snapshot_idx=snap_idx,
                    title_prefix=r"Standard PINN with SI",
                    save_path=os.path.join(neuron_dir, f"surface_small_{snap_name}.pdf"),
                    xticks=[0, 3, 6], yticks=[0, 5, 10],
                    zticks=[-1, 0, 1])

        plot_surface(act_large, x_large, t_large, labels_large,
                    neuron_idx=neuron_idx, snapshot_idx=snap_idx,
                    title_prefix=r"$Standard PINN$",
                    save_path=os.path.join(neuron_dir, f"surface_large_{snap_name}.pdf"),
                    xticks=[0, 3, 6], yticks=[90, 95, 100],
                    zticks=[-1, 0, 1])

    print(f"neuron {neuron_idx} 已保存")

print("所有神经元三维曲面已保存")
