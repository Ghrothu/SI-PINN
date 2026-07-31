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

# KdV 方程参数
eps = 0.12
mu = 8e-4
a = 5.0
c = 3.0 / 2.0

# ========== 1. 定义物理时间区间和平移量 ==========
t_min_phys, t_max_phys = 90.0, 100.0   # 物理时间区间
t_shift = t_min_phys                    # 平移量，网络输入 t' = t - 90
x_min, x_max = 0.0, 5.0

N_ic = 4000
N_bc = 4000
N_pde = 4000

adam_epochs = 30000
lbfgs_epochs = 5000

def sech(x):
    return 1.0 / torch.cosh(x)

def analytical_solution(x, t):
    """t 为物理时间"""
    return (c / 2) * sech((torch.sqrt(torch.tensor(c, device=x.device)) / 2) * (5 * x - (c * t) / 10 - a)) ** 2

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        layers = [nn.Linear(2, 60), nn.Tanh()]
        for _ in range(7):
            layers.append(nn.Linear(60, 60))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(60, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)

def record_snapshot(model, x_probe, t_probe):
    with torch.no_grad():
        inp = torch.cat([x_probe, t_probe], dim=1)
        activations = []
        x_cur = inp
        for i in range(0, 16, 2):
            x_cur = model.net[i](x_cur)
            x_cur = model.net[i+1](x_cur)
            activations.append(x_cur.cpu().numpy())
        act_array = np.stack(activations, axis=1)
    return act_array.reshape(100, 100, 8, 60)

# ========== 2. 修改数据生成函数：使用偏移后的时间 ==========
def generate_data():
    # 初始条件：物理时刻 t=90 → 网络输入 t'=0
    x_ic = torch.rand(N_ic, 1, device=device) * (x_max - x_min) + x_min
    t_ic_shifted = torch.zeros(N_ic, 1, device=device)          # 偏移后的时间 = 0
    u_ic = analytical_solution(x_ic, t_min_phys)                # 物理时间用 t_min_phys

    # 边界条件：t' ∈ [0, 10]
    t_bc_shifted = torch.rand(N_bc, 1, device=device) * (t_max_phys - t_min_phys)
    x0 = torch.zeros(N_bc, 1, device=device)
    x_right = torch.full((N_bc, 1), x_max, device=device)
    # 计算解析解时需要使用物理时间
    t_bc_phys = t_bc_shifted + t_shift
    u_bc_left = analytical_solution(x0, t_bc_phys)
    u_bc_right = analytical_solution(x_right, t_bc_phys)

    # PDE 内部残差点：t' ∈ [0, 10]
    x_pde = torch.rand(N_pde, 1, device=device) * (x_max - x_min) + x_min
    t_pde_shifted = torch.rand(N_pde, 1, device=device) * (t_max_phys - t_min_phys)

    return (x_ic, t_ic_shifted, u_ic, x0, x_right, t_bc_shifted, u_bc_left, u_bc_right, x_pde, t_pde_shifted)

# ========== 3. 误差评估：输入偏移时间 ==========
def compute_relative_error(model):
    x_vals = torch.linspace(x_min, x_max, 100, device=device).reshape(-1, 1)
    t_vals_phys = torch.linspace(t_min_phys, t_max_phys, 100, device=device).reshape(-1, 1)
    X, T_phys = torch.meshgrid(x_vals.squeeze(), t_vals_phys.squeeze(), indexing='ij')
    T_shifted = T_phys - t_shift
    with torch.no_grad():
        u_pred = model(X.reshape(-1, 1), T_shifted.reshape(-1, 1)).reshape(X.shape)
        u_true = analytical_solution(X, T_phys)
    error = torch.norm(u_true - u_pred) / torch.norm(u_true)
    return error.item()

def train(model, data):
    (x_ic, t_ic, u_ic, x0, x_right, t_bc, u_bc_left, u_bc_right, x_pde, t_pde) = data

    adam_optim = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100,
                                    history_size=100, line_search_fn='strong_wolfe')

    loss_history = {"total": [], "pde": [], "ic": [], "bc": [], "Data": [], "FP": []}

    # ========== 4. 探针网格使用偏移时间域 [0,10] ==========
    x_vals = torch.linspace(x_min, x_max, 100, device=device)
    t_vals = torch.linspace(0, t_max_phys - t_min_phys, 100, device=device)   # 偏移后 [0,10]
    X_grid, T_grid = torch.meshgrid(x_vals, t_vals, indexing='ij')
    x_probe = X_grid.reshape(-1, 1)
    t_probe = T_grid.reshape(-1, 1)

    snapshot_activations = []
    snapshot_labels = []

    def compute_loss(x_pde_curr, t_pde_curr):
        u_pred_ic = model(x_ic, t_ic)
        loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)

        u_left = model(x0, t_bc)
        u_right = model(x_right, t_bc)
        loss_bc = torch.mean((u_left - u_bc_left) ** 2) + torch.mean((u_right - u_bc_right) ** 2)

        u = model(x_pde_curr, t_pde_curr)
        du_dx = torch.autograd.grad(u, x_pde_curr, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        du_dt = torch.autograd.grad(u, t_pde_curr, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        d2u_dx2 = torch.autograd.grad(du_dx, x_pde_curr, grad_outputs=torch.ones_like(du_dx), create_graph=True)[0]
        d3u_dx3 = torch.autograd.grad(d2u_dx2, x_pde_curr, grad_outputs=torch.ones_like(d2u_dx2), create_graph=True)[0]
        residual = du_dt + eps * u * du_dx + mu * d3u_dx3
        loss_pde = torch.mean(residual ** 2)

        total = loss_ic + loss_bc + loss_pde
        return total, loss_pde, loss_ic, loss_bc

    print("=== Adam 训练阶段 ===")
    for epoch in range(adam_epochs + 1):
        if epoch % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, x_probe, t_probe))
            snapshot_labels.append(f"Adam_{epoch}")
        if epoch == adam_epochs:
            break

        adam_optim.zero_grad()
        x_pde_ad = x_pde.clone().detach().requires_grad_(True)
        t_pde_ad = t_pde.clone().detach().requires_grad_(True)
        total, loss_pde, loss_ic, loss_bc = compute_loss(x_pde_ad, t_pde_ad)
        total.backward()
        adam_optim.step()

        loss_history["total"].append(total.item())
        loss_history["pde"].append(loss_pde.item())
        loss_history["ic"].append(loss_ic.item())
        loss_history["bc"].append(loss_bc.item())
        loss_history["Data"].append(0.0)
        loss_history["FP"].append(0.0)

        if epoch % 1000 == 0:
            print(f"Adam Epoch {epoch:5d} | Total: {total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_ic.item():.4e} | BC: {loss_bc.item():.4e}")

    print("\n=== L-BFGS 训练阶段 ===")
    def closure():
        lbfgs_optim.zero_grad()
        x_pde_lb = x_pde.clone().detach().requires_grad_(True)
        t_pde_lb = t_pde.clone().detach().requires_grad_(True)
        total, loss_pde, loss_ic, loss_bc = compute_loss(x_pde_lb, t_pde_lb)
        total.backward()
        loss_history["total"].append(total.item())
        loss_history["pde"].append(loss_pde.item())
        loss_history["ic"].append(loss_ic.item())
        loss_history["bc"].append(loss_bc.item())
        loss_history["Data"].append(0.0)
        loss_history["FP"].append(0.0)
        return total

    for step in range(1, lbfgs_epochs + 1):
        lbfgs_optim.step(closure)
        if step % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, x_probe, t_probe))
            snapshot_labels.append(f"LBFGS_{step}")
        if step % 500 == 0:
            print(f"L-BFGS step {step:4d} | Last total loss: {loss_history['total'][-1]:.4e}")

    snapshots = {
        "activations": np.array(snapshot_activations),
        "labels":      np.array(snapshot_labels),
        "x_probe":     x_vals.cpu().numpy(),
        "t_probe":     t_vals.cpu().numpy(),
    }
    return loss_history, snapshots

# ========== 5. 绘图函数：横轴使用偏移时间 ==========
def plot_interval_shifted(model, loss_dict, case_name="shifted_pinn_kdv_90_100",
                          device="cpu", results_dir=None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    x = torch.linspace(x_min, x_max, 200, device=device)
    t_phys = torch.linspace(t_min_phys, t_max_phys, 200, device=device)
    X, T_phys = torch.meshgrid(x, t_phys, indexing='ij')
    T_shifted = T_phys - t_shift

    with torch.no_grad():
        u_pred = model(X.reshape(-1, 1), T_shifted.reshape(-1, 1)).reshape(X.shape).cpu().numpy()
    u_exact = analytical_solution(X, T_phys).cpu().numpy()

    vmin, vmax = float(u_exact.min()), float(u_exact.max())

    # Exact (横轴物理时间)
    plt.figure(figsize=(6, 4))
    im1 = plt.pcolormesh(T_phys.cpu(), X.cpu(), u_exact, shading="auto", cmap='rainbow',
                        vmin=vmin, vmax=vmax)
    plt.xlabel("t (physical)")
    plt.ylabel("x")
    plt.title("Exact")
    plt.xticks([90, 95, 100])
    plt.colorbar(im1, shrink=0.8, aspect=20, format='%.2f', pad=0.18)
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.savefig(f"{results_dir}/{case_name}_exact_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # PINN (横轴偏移时间 t')
    plt.figure(figsize=(6, 4))
    im2 = plt.pcolormesh(T_shifted.cpu(), X.cpu(), u_pred, shading="auto", cmap='rainbow',
                        vmin=vmin, vmax=vmax)
    plt.xlabel("t' = t - 90")
    plt.ylabel("x")
    plt.title("PINN (shifted input)")
    plt.xticks([0, 5, 10])
    plt.colorbar(im2, shrink=0.8, aspect=20, format='%.2f', pad=0.15)
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.savefig(f"{results_dir}/{case_name}_pinn_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # Loss (不变)
    plt.figure(figsize=(7, 4.5))
    plt.semilogy(loss_dict["total"], label="Total", linewidth=2)
    plt.semilogy(loss_dict["pde"],   label="PDE", linewidth=1.5)
    plt.semilogy(loss_dict["ic"],    label="IC", linewidth=1.5)
    plt.semilogy(loss_dict["bc"],    label="BC", linewidth=1.5)
    plt.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss with Adam and L-BFGS")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_loss_90_100.pdf", dpi=600)
    plt.close()

if __name__ == '__main__':
    print(f"偏移 PINN 求解 KdV 方程: 物理 t ∈ [{t_min_phys}, {t_max_phys}], 网络输入 t' = t-90 ∈ [0,10]")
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
    save_path = os.path.join(results_dir, "shifted_snapshots_kdv.npz")
    np.savez(save_path, **snapshots)
    print("快照已保存: results/shifted_snapshots_kdv.npz")

    # 保存预测解（t 轴还原为物理时间）
    x_plot = torch.linspace(x_min, x_max, 100, device=device)
    t_plot_phys = torch.linspace(t_min_phys, t_max_phys, 100, device=device)
    X_plot, T_plot_phys = torch.meshgrid(x_plot, t_plot_phys, indexing='ij')
    T_plot_shifted = T_plot_phys - t_shift
    with torch.no_grad():
        u_pred = model(X_plot.reshape(-1, 1), T_plot_shifted.reshape(-1, 1)).reshape(100, 100)
    np.save(os.path.join(results_dir, "u_pred_si.npy"),  u_pred.cpu().numpy())
    np.save(os.path.join(results_dir, "x_plot.npy"),     x_plot.cpu().numpy())
    # np.save(os.path.join(results_dir, "t_plot.npy"),     t_plot_phys.cpu().numpy())
    print("偏移预测解已保存")

    plot_interval_shifted(model, loss_history,
                        case_name="shifted_pinn_kdv_90_100", device=device)
    print("结果图像已保存至 ./results/ 目录")