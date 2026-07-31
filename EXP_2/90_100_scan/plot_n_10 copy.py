'''
单独绘制第10个神经元(index=9)的激活值随真实时间 t 变化的折线图

注：原版是对二维PDE u(x,t) 画3D曲面/等高线图。ODE 场景下 u(t) 只有一维自变量，
    某个神经元的激活值 σ(t) 本身就是一元函数，3D曲面和contourf不再适用，
    改为直接画激活值 vs 真实时间 t 的折线对比图。
'''
import numpy as np
import matplotlib.pyplot as plt
import os
plt.rcParams['text.usetex'] = True
plt.rcParams['text.latex.preamble'] = r'\usepackage{amsmath, amssymb}'
script_dir = os.path.dirname(os.path.abspath(__file__))
PATH_SMALL = script_dir + "/results/shifted_snapshots.npz"   # t' ∈ [0, 10]（局部坐标，SI-PINN）
PATH_LARGE = script_dir + "/results/snapshots.npz"            # t ∈ [90, 100]（真实坐标，标准PINN）
RES_DIR = script_dir + "/neuron_10"
os.makedirs(RES_DIR, exist_ok=True)

LAYER_IDX = 0
T_OFFSET = 90.0   # 必须和训练脚本里的坐标偏移量一致

def load_snapshots(path):
    data = np.load(path, allow_pickle=True)
    return data["activations"], data["labels"], data["t_probe"]

act_small, labels_small, t_small = load_snapshots(PATH_SMALL)
act_large, labels_large, t_large = load_snapshots(PATH_LARGE)

t_small_real = t_small + T_OFFSET  # 局部坐标映射回真实时间，才能和标准PINN对齐比较

snap_list = [
    (0,  "epoch0"),
    (5,  "epoch5000"),
    (10, "epoch10000"),
    (15, "epoch15000"),
    (20, "epoch20000"),
    (22, "epoch22000"),
]

neuron_idx = 5
for snap_idx, snap_name in snap_list:
    act_neuron_large = act_large[snap_idx, :, LAYER_IDX, neuron_idx]  # (N_probe,)
    act_neuron_small = act_small[snap_idx, :, LAYER_IDX, neuron_idx]  # (N_probe,)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t_large, act_neuron_large, linewidth=2, color='red', label="The standard PINN")
    ax.plot(t_small_real, act_neuron_small, linewidth=2, color='black',label="SI-PINN")
    ax.set_ylabel(r"$\boldsymbol{a}_1$", fontsize=15)   # 用全局的usetex=True渲染
    ax.set_xlabel("$t$", fontsize=15)
    ax.xaxis.get_label().set_usetex(False) 
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(['-1', '0', '1'], fontsize=10)
    ax.set_xticks([90, 95, 100])
    # ax.set_title(f"neuron {neuron_idx} | {snap_name}", fontsize=15)
    ax.legend(frameon=False, fontsize=12, loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(RES_DIR, f"activation_n{neuron_idx}_{snap_name}.pdf"),
                dpi=600, bbox_inches='tight')
    plt.savefig(os.path.join(RES_DIR, f"activation_n{neuron_idx}_{snap_name}.png"),
                dpi=600, bbox_inches='tight')
    plt.close()
    print(f"已保存: activation_n{neuron_idx}_{snap_name}.pdf")