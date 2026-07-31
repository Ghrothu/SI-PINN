'''
单独绘制第10个神经元(index=9)在不同快照下激活值随 t 变化的折线图（PT-PINN，单一数据集）
'''
import numpy as np
import matplotlib.pyplot as plt
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
PATH = script_dir + "/results/snapshots_formal.npz"
RES_DIR = script_dir + "/neuron_10"
os.makedirs(RES_DIR, exist_ok=True)

LAYER_IDX = 0

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["t_probe"]

act, labels, t_probe = load_snapshots(PATH)
n_snapshots = act.shape[0]

# 按标签选取几个有代表性的快照（若快照数不足则自动跳过越界的）
snap_list = [
    (0,  "epoch0"),
    (5,  "epoch5000"),
    (10, "epoch10000"),
    (15, "epoch15000"),
    (20, "epoch20000"),
    (n_snapshots - 1, "final"),
]
snap_list = [(idx, name) for idx, name in snap_list if idx < n_snapshots]

neuron_idx = 5
for snap_idx, snap_name in snap_list:
    act_neuron = act[snap_idx, :, LAYER_IDX, neuron_idx]  # (N_probe,)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t_probe, act_neuron, linewidth=2, color='black')
    ax.set_xlabel("t", fontsize=15)
    ax.set_ylabel(r"$\sigma$", fontsize=15)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(f"PT-PINN | neuron {neuron_idx} | {snap_name}", fontsize=15)
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, f"activation_n{neuron_idx}_{snap_name}.pdf"),
                dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(RES_DIR, f"activation_n{neuron_idx}_{snap_name}.png"),
                dpi=600, bbox_inches='tight')
    plt.close()
    print(f"已保存: activation_n{neuron_idx}_{snap_name}.pdf")