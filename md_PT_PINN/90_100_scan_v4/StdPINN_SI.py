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
t_min_phys, t_max_phys = 90.0, 100.0   # 物理时间区间
t_shift = t_min_phys                     # 平移量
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

def generate_data():
    # 初始条件 (物理时刻 t=90 → t_shifted=0)
    x_ic = torch.rand(N_ic, 1, device=device) * (x_max - x_min) + x_min
    t_ic_shifted = torch.zeros(N_ic, 1, device=device)
    u_ic = torch.sin(x_ic - β * t_min_phys)   # sin(x-90)

    # 边界条件 (t_shifted ∈ [0,10])
    t_bc_shifted = torch.rand(N_bc, 1, device=device) * (t_max_phys - t_min_phys)
    x0 = torch.zeros(N_bc, 1, device=device)
    x2pi = torch.full((N_bc, 1), x_max, device=device)

    # PDE 内部残差点 (t_shifted ∈ [0,10])
    x_pde = torch.rand(N_pde, 1, device=device) * (x_max - x_min) + x_min
    t_pde_shifted = torch.rand(N_pde, 1, device=device) * (t_max_phys - t_min_phys)

    return (x_ic, t_ic_shifted, u_ic, x0, x2pi, t_bc_shifted, x_pde, t_pde_shifted)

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

def compute_relative_error(model):
    x_vals = torch.linspace(x_min, x_max, 100, device=device).reshape(-1,1)
    t_vals = torch.linspace(t_min_phys, t_max_phys, 100, device=device).reshape(-1,1)
    X, T_phys = torch.meshgrid(x_vals.squeeze(), t_vals.squeeze(), indexing='ij')
    T_shifted = T_phys - t_shift
    with torch.no_grad():
        u_pred = model(X.reshape(-1,1), T_shifted.reshape(-1,1)).reshape(X.shape)
        u_true = torch.sin(X - β * T_phys)
    error = torch.norm(u_true - u_pred) / torch.norm(u_true)
    return error.item()

def train(model, data):
    (x_ic, t_ic, u_ic, x0, x2pi, t_bc, x_pde, t_pde) = data

    adam_optim = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optim = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100,
                                    history_size=100, line_search_fn='strong_wolfe')
    loss_history = {"total": [], "pde": [], "ic": [], "bc": [], "Data": [], "FP": []}
    t_min, t_max = 0.0, 10.0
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

    print("=== Adam 训练阶段 ===")
    for epoch in range(adam_epochs + 1):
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
        "activations": np.array(snapshot_activations),  # (23, 100, 100)
        "labels":      np.array(snapshot_labels),        # (23,)
        "x_probe":     x_vals.cpu().numpy(),             # (100,)
        "t_probe":     t_vals.cpu().numpy(),             # (100,)
    }
    return loss_history, snapshots

def plot_shifted(model, loss_dict, beta=1, case_name="shifted_pinn_90_100",
                 device="cpu", results_dir=None):
    if results_dir is None:
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(results_dir, exist_ok=True)

    x = torch.linspace(0, 2*np.pi, 200, device=device)
    t_phys = torch.linspace(90, 100, 200, device=device)
    X, T_phys = torch.meshgrid(x, t_phys, indexing='ij')
    T_shifted = T_phys - 90

    with torch.no_grad():
        u_pred = model(X.reshape(-1,1), T_shifted.reshape(-1,1)).reshape(X.shape).cpu().numpy()
    u_exact = torch.sin(X - beta * T_phys).cpu().numpy()

    # Exact
    plt.figure(figsize=(6,4))
    im1 = plt.pcolormesh(T_phys.cpu(), X.cpu(), u_exact, shading="auto", cmap='rainbow', vmin=-1, vmax=1)
    plt.xlabel("t"); plt.ylabel("x"); plt.title("Exact")
    plt.xticks([90,95,100])
    plt.colorbar(im1, shrink=0.8, aspect=20, format='%.1f', ticks=np.arange(-1,1.1,0.5), pad=0.18)
    plt.tight_layout(rect=[0,0,0.88,1])
    plt.savefig(f"{results_dir}/{case_name}_exact_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # PINN
    T_shifted = T_phys - 90   # 已在 plot_shifted 开头计算过，此处直接使用
    plt.figure(figsize=(6,4))
    # 用 T_shifted 代替 T_phys
    im2 = plt.pcolormesh(T_shifted.cpu(), X.cpu(), u_pred, shading="auto", cmap='rainbow')
    vmin, vmax = u_pred.min(), u_pred.max()
    if np.abs(vmax) < 1e-10:
        ticks_pinn = np.linspace(vmin, vmax, 4)
        cb2 = plt.colorbar(im2, shrink=0.8, aspect=20, pad=0.15)
        cb2.set_ticks(ticks_pinn)
    else:
        ticks_pinn = np.linspace(vmin, vmax, 4)
        magnitude = int(np.floor(np.log10(np.abs(vmax))))
        scale_factor = 10**magnitude
        tick_labels = [f'{t/scale_factor:.1f}' for t in ticks_pinn]
        cb2 = plt.colorbar(im2, shrink=0.8, aspect=20, ticks=ticks_pinn, pad=0.15)
        cb2.ax.set_yticklabels(tick_labels)
        # cb2.ax.text(0.5, 1.08, f'×10$^{{{magnitude}}}$', transform=cb2.ax.transAxes, ha='center', va='bottom', fontsize=10)
    plt.xlabel("t'")                     # 横轴标签已经是偏移时间
    plt.ylabel("x")
    plt.title("PINN")
    plt.xticks([0, 5, 10])              # 修改刻度为偏移后的数值
    plt.tight_layout(rect=[0,0,0.88,1])
    plt.savefig(f"{results_dir}/{case_name}_pinn_90_100.pdf", dpi=600, bbox_inches='tight')
    plt.close()

    # Loss
    plt.figure(figsize=(7,4.5))
    plt.semilogy(loss_dict["total"], label="Total", linewidth=2)
    plt.semilogy(loss_dict["pde"], label="PDE", linewidth=1.5)
    plt.semilogy(loss_dict["ic"], label="IC", linewidth=1.5)
    plt.semilogy(loss_dict["bc"], label="BC", linewidth=1.5)
    plt.legend(loc='upper right', fontsize=9, frameon=False, ncol=2)
    plt.xlabel("Iteration"); plt.ylabel("Loss")
    plt.title("Training Loss with Adam and L-BFGS")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/{case_name}_loss_90_100.pdf", dpi=600)
    plt.close()

if __name__ == '__main__':
    print(f"偏移 PINN 求解对流方程: 物理 t ∈ [90,100], 网络输入 t' = t-90 ∈ [0,10]")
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
    save_path = os.path.join(results_dir, "shifted_snapshots.npz")
    np.savez(save_path, **snapshots)
    print("快照已保存: results/shifted_snapshots.npz")
    # 保存预测解，t轴还原到物理域[90,100]
    x_plot = torch.linspace(x_min, x_max, 100, device=device)
    t_plot_phys = torch.linspace(t_min_phys, t_max_phys, 100, device=device)
    X_plot, T_plot_phys = torch.meshgrid(x_plot, t_plot_phys, indexing='ij')
    T_plot_shifted = T_plot_phys - t_shift
    with torch.no_grad():
        u_pred = model(X_plot.reshape(-1, 1), T_plot_shifted.reshape(-1, 1)).reshape(100, 100)
    np.save(os.path.join(results_dir, "u_pred_si.npy"), u_pred.cpu().numpy())
    np.save(os.path.join(results_dir, "x_plot.npy"),    x_plot.cpu().numpy())
    np.save(os.path.join(results_dir, "t_plot.npy"),    t_plot_phys.cpu().numpy())
    print("偏移预测解已保存")
    plot_shifted(model, loss_history, beta=β, case_name="shifted_pinn_90_100", device=device)
    print("结果图像已保存至 ./results/ 目录")