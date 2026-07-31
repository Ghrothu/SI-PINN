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

β = 1.0
t_min, t_max = 90.0, 100.0
x_min, x_max = 0.0, 2 * np.pi

N_ic = 1000
N_bc = 1000
N_pde = 1000

adam_epochs = 20000
lbfgs_epochs = 5000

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
        for i in range(0, 16, 2):          # net[0,2,4,...,14] 是 Linear
            x_cur = model.net[i](x_cur)    # Linear
            x_cur = model.net[i+1](x_cur)  # Tanh
            activations.append(x_cur.cpu().numpy())  # (10000, 60)
        # activations: 8个 (10000, 60) 的列表
        act_array = np.stack(activations, axis=1)    # (10000, 8, 60)
    return act_array.reshape(100, 100, 8, 60)        # (100, 100, 8, 60)

def generate_data():
    x_ic = torch.rand(N_ic, 1, device=device) * (x_max - x_min) + x_min
    t_ic = torch.full((N_ic, 1), t_min, device=device)
    u_ic = torch.sin(x_ic - β * t_ic)

    t_bc = torch.rand(N_bc, 1, device=device) * (t_max - t_min) + t_min
    x0 = torch.zeros(N_bc, 1, device=device)
    x2pi = torch.full((N_bc, 1), x_max, device=device)

    x_pde = torch.rand(N_pde, 1, device=device) * (x_max - x_min) + x_min
    t_pde = torch.rand(N_pde, 1, device=device) * (t_max - t_min) + t_min

    return (x_ic, t_ic, u_ic, x0, x2pi, t_bc, x_pde, t_pde)

def compute_relative_error(model):
    x_vals = torch.linspace(x_min, x_max, 100, device=device).reshape(-1, 1)
    t_vals = torch.linspace(t_min, t_max, 100, device=device).reshape(-1, 1)
    X, T = torch.meshgrid(x_vals.squeeze(), t_vals.squeeze(), indexing='ij')
    with torch.no_grad():
        u_pred = model(X.reshape(-1, 1), T.reshape(-1, 1)).reshape(X.shape)
        u_true = torch.sin(X - β * T)
    error = torch.norm(u_true - u_pred) / torch.norm(u_true)
    return error.item()

def train(model, data):
    (x_ic, t_ic, u_ic, x0, x2pi, t_bc, x_pde, t_pde) = data

    adam_optim = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100,
                                    history_size=100, line_search_fn='strong_wolfe')

    loss_history = {"total": [], "pde": [], "ic": [], "bc": [], "Data": [], "FP": []}

    # 探针网格构造
    x_vals = torch.linspace(x_min, x_max, 100, device=device)
    t_vals = torch.linspace(t_min, t_max, 100, device=device)
    X_grid, T_grid = torch.meshgrid(x_vals, t_vals, indexing='ij')  # (100, 100)
    x_probe = X_grid.reshape(-1, 1)   # (10000, 1)
    t_probe = T_grid.reshape(-1, 1)   # (10000, 1)

    snapshot_activations = []
    snapshot_labels = []

    def compute_loss(x_pde_curr, t_pde_curr):
        u_pred_ic = model(x_ic, t_ic)
        loss_ic = torch.mean((u_pred_ic - u_ic) ** 2)

        u0 = model(x0, t_bc)
        u2pi = model(x2pi, t_bc)
        loss_bc = torch.mean((u0 - u2pi) ** 2)

        u = model(x_pde_curr, t_pde_curr)
        du_dx = torch.autograd.grad(u, x_pde_curr, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        du_dt = torch.autograd.grad(u, t_pde_curr, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        loss_pde = torch.mean((du_dt + β * du_dx) ** 2)

        total = loss_ic + loss_bc + loss_pde
        return total, loss_pde, loss_ic, loss_bc

    # Adam 阶段
    print("=== Adam 训练阶段 ===")
    for epoch in range(adam_epochs + 1):   # +1 使 epoch=20000 也能被记录
        # Adam 阶段每 1000 epoch 记录一次（含 epoch=0）
        if epoch % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, x_probe, t_probe))
            snapshot_labels.append(f"Adam_{epoch}")

        if epoch == adam_epochs:           # 记录完最后一帧后退出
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

    # L-BFGS 阶段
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

    for step in range(1, lbfgs_epochs + 1):   # 从 1 开始计数
        lbfgs_optim.step(closure)

        # L-BFGS 每 1000 step 记录一次
        if step % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, x_probe, t_probe))
            snapshot_labels.append(f"LBFGS_{step}")

        if step % 500 == 0:
            print(f"L-BFGS step {step:4d} | Last total loss: {loss_history['total'][-1]:.4e}")

    # 保存快照并返回
    snapshots = {
        "activations": np.array(snapshot_activations),  # (23, 100, 100)
        "labels":      np.array(snapshot_labels),        # (23,)
        "x_probe":     x_vals.cpu().numpy(),             # (100,)
        "t_probe":     t_vals.cpu().numpy(),             # (100,)
    }
    return loss_history, snapshots

def plot_interval_90100_standard(model, loss_dict, beta=1, case_name="standard_pinn_90_100",
                                device="cpu", results_dir=None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    x = torch.linspace(0, 2*np.pi, 200, device=device)
    t = torch.linspace(90, 100, 200, device=device)
    X, T = torch.meshgrid(x, t, indexing='ij')

    with torch.no_grad():
        u_pred = model(X.reshape(-1, 1), T.reshape(-1, 1)).reshape(X.shape).cpu().numpy()
    u_exact = torch.sin(X - beta * T).cpu().numpy()

    plt.figure(figsize=(6, 4))
    im1 = plt.pcolormesh(T.cpu(), X.cpu(), u_exact, shading="auto", cmap='rainbow',
                        vmin=-1.0, vmax=1.0)
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("Exact")
    plt.xticks([90, 95, 100])
    cb1 = plt.colorbar(im1, shrink=0.8, aspect=20, format='%.1f',
                    ticks=np.arange(-1.0, 1.1, 0.5), pad=0.18)
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.subplots_adjust(top=0.90)
    plt.savefig(f"{results_dir}/{case_name}_exact_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(6, 4))
    im2 = plt.pcolormesh(T.cpu(), X.cpu(), u_pred, shading="auto", cmap='rainbow')
    vmin, vmax = u_pred.min(), u_pred.max()
    if np.abs(vmax) < 1e-10:
        ticks_pinn = np.linspace(vmin, vmax, 4)
        cb2 = plt.colorbar(im2, shrink=0.8, aspect=20, pad=0.15)
        cb2.set_ticks(ticks_pinn)
        cb2.ax.tick_params(labelsize=10)
    else:
        ticks_pinn = np.linspace(vmin, vmax, 4)
        magnitude = int(np.floor(np.log10(np.abs(vmax))))
        scale_factor = 10 ** magnitude
        tick_labels = [f'{tick/scale_factor:.1f}' for tick in ticks_pinn]
        cb2 = plt.colorbar(im2, shrink=0.8, aspect=20, ticks=ticks_pinn, pad=0.15)
        cb2.ax.set_yticklabels(tick_labels)
        cb2.ax.tick_params(labelsize=10)
        cb2.ax.text(0.5, 1.08, f'×10$^{{{magnitude}}}$',
                    transform=cb2.ax.transAxes, ha='center', va='bottom', fontsize=10)
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title("PINN")
    plt.xticks([90, 95, 100])
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    plt.savefig(f"{results_dir}/{case_name}_pinn_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(7, 4.5))
    plt.semilogy(loss_dict["total"], label="Total", linewidth=2)
    plt.semilogy(loss_dict["pde"],   label="PDE", linewidth=1.5)
    plt.semilogy(loss_dict["ic"],    label="IC", linewidth=1.5)
    plt.semilogy(loss_dict["bc"],    label="BC", linewidth=1.5)
    if len(loss_dict["Data"]) > 0:
        plt.semilogy(loss_dict["Data"], label="Data", linewidth=1.5)
    if len(loss_dict["FP"]) > 0:
        plt.semilogy(loss_dict["FP"],   label="FP", linewidth=1.5)
    plt.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title("Training Loss with Adam and L-BFGS")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_loss_90_100.pdf", dpi=600)
    plt.close()

if __name__ == '__main__':
    print(f"标准 PINN 求解对流方程: t ∈ [{t_min}, {t_max}], x ∈ [{x_min}, {x_max}]")
    model = PINN().to(device)
    data = generate_data()
    start_time = time.time()

    # 接收 snapshots
    loss_history, snapshots = train(model, data)

    elapsed = time.time() - start_time
    error = compute_relative_error(model)
    print(f"\n训练完成，总耗时: {elapsed:.2f} 秒")
    print(f"全域相对误差 (L2): {error*100:.6f}%")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    save_path = os.path.join(results_dir, "snapshots.npz")
    np.savez(save_path, **snapshots)
    print("快照已保存: results/snapshots.npz")
    # 保存预测解和真实解
    x_plot = torch.linspace(x_min, x_max, 100, device=device)
    t_plot = torch.linspace(t_min, t_max, 100, device=device)
    X_plot, T_plot = torch.meshgrid(x_plot, t_plot, indexing='ij')
    with torch.no_grad():
        u_pred = model(X_plot.reshape(-1, 1), T_plot.reshape(-1, 1)).reshape(100, 100)
    u_exact = torch.sin(X_plot - β * T_plot)
    np.save(os.path.join(results_dir, "u_pred.npy"),  u_pred.cpu().numpy())
    np.save(os.path.join(results_dir, "u_exact.npy"), u_exact.cpu().numpy())
    np.save(os.path.join(results_dir, "x_plot.npy"),  x_plot.cpu().numpy())
    np.save(os.path.join(results_dir, "t_plot.npy"),  t_plot.cpu().numpy())
    print("预测解和真实解已保存")
    plot_interval_90100_standard(model, loss_history, beta=β,
                                case_name="standard_pinn_90_100", device=device)
    print("结果图像已保存至 ./results/ 目录")