import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import os
import time
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ODE: du/dt = 0.1 + cos(t)，解析解 u(t) = 0.1*t + sin(t)
# 坐标偏移：网络在局部坐标 t' = t - T_OFFSET 上训练，真实物理时间 t = t' + T_OFFSET
T_OFFSET = 90.0
t_min, t_max = 0.0, 10.0

N_ic = 1000
N_pde = 1000
N_probe = 100   # 探针点数（仅 t 一维，无需 100x100 网格）

adam_epochs = 20000
lbfgs_epochs = 5000

def analytical_solution(t):
    return 0.1 * t + torch.sin(t)

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        layers = [nn.Linear(1, 60), nn.Tanh()]
        for _ in range(7):
            layers.append(nn.Linear(60, 60))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(60, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        return self.net(t)

def record_snapshot(model, t_probe):
    with torch.no_grad():
        activations = []
        x_cur = t_probe
        for i in range(0, 16, 2):          # net[0,2,4,...,14] 是 Linear
            x_cur = model.net[i](x_cur)    # Linear
            x_cur = model.net[i+1](x_cur)  # Tanh
            activations.append(x_cur.cpu().numpy())  # (N_probe, 60)
        # activations: 8个 (N_probe, 60) 的列表
        act_array = np.stack(activations, axis=1)    # (N_probe, 8, 60)
    return act_array

def generate_data():
    # 初始条件：局部坐标 t' = t_min 处（即真实时间 T_OFFSET）的精确解析值
    t_ic = torch.full((N_ic, 1), t_min, device=device)
    u_ic = analytical_solution(t_ic + T_OFFSET)

    t_pde = torch.rand(N_pde, 1, device=device) * (t_max - t_min) + t_min

    return (t_ic, u_ic, t_pde)

def compute_relative_error(model):
    t_vals = torch.linspace(t_min, t_max, 1000, device=device).reshape(-1, 1)
    with torch.no_grad():
        u_pred = model(t_vals)
        u_true = analytical_solution(t_vals + T_OFFSET)
    error = torch.norm(u_true - u_pred) / torch.norm(u_true)
    return error.item()

def train(model, data):
    (t_ic, u_ic, t_pde) = data

    adam_optim = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100,
                                    history_size=100, line_search_fn='strong_wolfe')

    loss_history = {"total": [], "pde": [], "ic": [], "Data": [], "FP": []}

    # 探针网格构造
    t_probe = torch.linspace(t_min, t_max, N_probe, device=device).reshape(-1, 1)

    snapshot_activations = []
    snapshot_labels = []

    def compute_loss(t_pde_curr):
        u_pred_ic = model(t_ic)
        loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)

        u = model(t_pde_curr)
        du_dt = torch.autograd.grad(u, t_pde_curr, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        loss_pde = torch.mean((du_dt - 0.1 - torch.cos(t_pde_curr + T_OFFSET)) ** 2)

        total = loss_ic + loss_pde
        return total, loss_pde, loss_ic

    # Adam 阶段
    print("=== Adam 训练阶段 ===")
    for epoch in range(adam_epochs + 1):   # +1 使 epoch=20000 也能被记录
        if epoch % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, t_probe))
            snapshot_labels.append(f"Adam_{epoch}")

        if epoch == adam_epochs:           # 记录完最后一帧后退出
            break

        adam_optim.zero_grad()
        t_pde_ad = t_pde.clone().detach().requires_grad_(True)
        total, loss_pde, loss_ic = compute_loss(t_pde_ad)
        total.backward()
        adam_optim.step()

        loss_history["total"].append(total.item())
        loss_history["pde"].append(loss_pde.item())
        loss_history["ic"].append(loss_ic.item())
        loss_history["Data"].append(0.0)
        loss_history["FP"].append(0.0)

        if epoch % 1000 == 0:
            print(f"Adam Epoch {epoch:5d} | Total: {total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_ic.item():.4e}")

    # L-BFGS 阶段
    print("\n=== L-BFGS 训练阶段 ===")
    def closure():
        lbfgs_optim.zero_grad()
        t_pde_lb = t_pde.clone().detach().requires_grad_(True)
        total, loss_pde, loss_ic = compute_loss(t_pde_lb)
        total.backward()
        loss_history["total"].append(total.item())
        loss_history["pde"].append(loss_pde.item())
        loss_history["ic"].append(loss_ic.item())
        loss_history["Data"].append(0.0)
        loss_history["FP"].append(0.0)
        return total

    for step in range(1, lbfgs_epochs + 1):   # 从 1 开始计数
        lbfgs_optim.step(closure)

        if step % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, t_probe))
            snapshot_labels.append(f"LBFGS_{step}")

        if step % 500 == 0:
            print(f"L-BFGS step {step:4d} | Last total loss: {loss_history['total'][-1]:.4e}")

    snapshots = {
        "activations": np.array(snapshot_activations),  # (23, N_probe, 8, 60)
        "labels":      np.array(snapshot_labels),        # (23,)
        "t_probe":     t_probe.detach().cpu().numpy().flatten(),  # (N_probe,)
    }
    return loss_history, snapshots

def plot_interval_shifted_standard(model, loss_dict, case_name="standard_pinn_ode_shifted_0_10",
                                device="cpu", results_dir=None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    t = torch.linspace(t_min, t_max, 500, device=device).reshape(-1, 1)  # 局部坐标 t'
    with torch.no_grad():
        u_pred = model(t).cpu().numpy().flatten()
    u_exact = analytical_solution(t + T_OFFSET).cpu().numpy().flatten()
    t_np = t.cpu().numpy().flatten()  # 横轴仍用局部坐标 t'，对应真实时间 t' + T_OFFSET

    # 预测解 vs 精确解 对比曲线
    plt.figure(figsize=(7, 4.5))
    plt.plot(t_np, u_exact, label="Exact", linewidth=2)
    plt.plot(t_np, u_pred, label="PINN", linewidth=1.5, linestyle="--")
    plt.xlabel("t' (local, t = t' + %.0f)" % T_OFFSET)
    plt.ylabel("u")
    plt.title("Standard PINN vs Exact Solution (Shifted Coordinates)")
    plt.legend(loc='best', fontsize=9, frameon=False)
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_solution.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # 误差曲线
    plt.figure(figsize=(7, 4.5))
    plt.plot(t_np, np.abs(u_exact - u_pred))
    plt.xlabel("t")
    plt.ylabel("|Error|")
    plt.title("Absolute Error")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_abs_error.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # 训练损失曲线
    plt.figure(figsize=(7, 4.5))
    plt.semilogy(loss_dict["total"], label="Total", linewidth=2)
    plt.semilogy(loss_dict["pde"],   label="PDE", linewidth=1.5)
    plt.semilogy(loss_dict["ic"],    label="IC", linewidth=1.5)
    if len(loss_dict["Data"]) > 0:
        plt.semilogy(loss_dict["Data"], label="Data", linewidth=1.5)
    if len(loss_dict["FP"]) > 0:
        plt.semilogy(loss_dict["FP"],   label="FP", linewidth=1.5)
    plt.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss with Adam and L-BFGS")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_loss.pdf", dpi=600)
    plt.close()

if __name__ == '__main__':
    print(f"标准 PINN 求解非齐次ODE（坐标偏移）: du/dt = 0.1 + cos(t), "
        f"局部坐标 t' ∈ [{t_min}, {t_max}], 真实时间 t = t' + {T_OFFSET}")
    model = PINN().to(device)
    data = generate_data()
    start_time = time.time()

    loss_history, snapshots = train(model, data)

    elapsed = time.time() - start_time
    error = compute_relative_error(model)
    print(f"\n训练完成，总耗时: {elapsed:.2f} 秒")
    print(f"全域相对误差 (L2): {error*100:.6f}%")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, "shifted_snapshots.npz")
    np.savez(save_path, **snapshots)
    print("快照已保存: results/shifted_snapshots.npz")

    # 保存预测解和真实解
    t_plot = torch.linspace(t_min, t_max, 1000, device=device).reshape(-1, 1)  # 局部坐标
    with torch.no_grad():
        u_pred = model(t_plot).flatten()
    u_exact = analytical_solution(t_plot + T_OFFSET).flatten()
    np.save(os.path.join(results_dir, "u_pred_si.npy"),  u_pred.cpu().numpy())
    np.save(os.path.join(results_dir, "u_exact.npy"), u_exact.cpu().numpy())
    # np.save(os.path.join(results_dir, "t_plot.npy"),  t_plot.cpu().numpy().flatten())
    print("预测解和真实解已保存")

    plot_interval_shifted_standard(model, loss_history,
                                case_name="standard_pinn_ode_shifted_0_10", device=device)
    print("结果图像已保存至 ./results/ 目录")