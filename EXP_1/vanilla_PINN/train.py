import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
import scipy.io as sio

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

# ── 日志 ──────────────────────────────────────────────────────────────────────
log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_log.txt")
with open(log_file, "w", encoding="utf-8") as f:
    f.write("训练日志开始\n")

# ── 随机种子 ──────────────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── 物理参数 ──────────────────────────────────────────────────────────────────
T_end = 100.0           # 总时间
beta  = 1.0             # 对流系数（β）

# ── 采样点数 ──────────────────────────────────────────────────────────────────
N_ic  = 2000            # 初始条件点
N_bc  = 2000            # 边界条件点
N_pde = 2000           # PDE 残差点

# ── 训练轮次 ──────────────────────────────────────────────────────────────────
ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000

# ── 网络结构 ──────────────────────────────────────────────────────────────────
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 60),
            nn.Tanh(),
            *[nn.Sequential(nn.Linear(60, 60), nn.Tanh()) for _ in range(7)],
            nn.Linear(60, 1)
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


# ── 损失函数 ──────────────────────────────────────────────────────────────────
def loss_pde(model, x, t):
    """PDE 残差：u_t + β * u_x = 0"""
    u = model(x, t)
    du_dt = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    du_dx = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    return torch.mean((du_dt + beta * du_dx) ** 2)


def loss_ic(model, x, t, u_true):
    """初始条件：u(x, 0) = sin(x)"""
    return torch.mean((model(x, t) - u_true) ** 2)


def loss_bc(model, x0, x2pi, t):
    """周期边界条件：u(0, t) = u(2π, t)"""
    return torch.mean((model(x0, t) - model(x2pi, t)) ** 2)


# ── 数据采样 ──────────────────────────────────────────────────────────────────
def sample_data():
    # PDE 残差点
    x_pde = (2 * np.pi * torch.rand(N_pde, 1)).to(device)
    t_pde = (T_end   * torch.rand(N_pde, 1)).to(device)
    x_pde.requires_grad_(True)
    t_pde.requires_grad_(True)

    # 初始条件点：t = 0
    x_ic = (2 * np.pi * torch.rand(N_ic, 1)).to(device)
    t_ic = torch.zeros(N_ic, 1, device=device)
    u_ic = torch.sin(x_ic)

    # 周期边界点
    t_bc   = (T_end * torch.rand(N_bc, 1)).to(device)
    x_bc_0 = torch.zeros(N_bc, 1, device=device)
    x_bc_L = (2 * np.pi * torch.ones(N_bc, 1)).to(device)

    return x_pde, t_pde, x_ic, t_ic, u_ic, t_bc, x_bc_0, x_bc_L


# ── LBFGS 闭包 ────────────────────────────────────────────────────────────────
def make_closure(model, optimizer,
                x_pde, t_pde,
                x_ic, t_ic, u_ic,
                t_bc, x_bc_0, x_bc_L):
    def closure():
        optimizer.zero_grad()
        x_pde.requires_grad_(True)
        t_pde.requires_grad_(True)
        l_pde = loss_pde(model, x_pde, t_pde)
        l_ic  = loss_ic(model, x_ic, t_ic, u_ic)
        l_bc  = loss_bc(model, x_bc_0, x_bc_L, t_bc)
        total = l_pde + l_ic + l_bc
        total.backward()
        return total
    return closure


# ── 验证 ──────────────────────────────────────────────────────────────────────
def verify(model):
    model.eval()
    N_v = 1000
    x_v = torch.linspace(0, 2 * np.pi, N_v, device=device)
    t_v = torch.linspace(0, T_end,     N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')   # shape: (N_v, N_v)
    X_flat = X.reshape(-1, 1)
    T_flat = T.reshape(-1, 1)

    with torch.no_grad():
        u_pred = model(X_flat, T_flat).reshape(N_v, N_v)

    u_real = torch.sin(X - beta * T)

    u_pred_np = u_pred.cpu().numpy()
    u_real_np = u_real.cpu().numpy()
    err_abs = np.mean(np.abs(u_pred_np - u_real_np))
    err_rel = (np.linalg.norm((u_pred_np - u_real_np).flatten(), 2)
            / np.linalg.norm(u_real_np.flatten(), 2))

    msg = (f"[验证] 区间 [0,{int(T_end)}]  "
        f"相对误差: {err_rel:.4e}  绝对误差: {err_abs:.4e}")
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

    # 保存验证数据
    verify_dir = os.path.join(py_path, 'verify_data')
    os.makedirs(verify_dir, exist_ok=True)
    sio.savemat(os.path.join(verify_dir, 'verify_standard_pinn.mat'), {
        'x': x_v.cpu().numpy(),
        't': t_v.cpu().numpy(),
        'u_pred': u_pred_np,
        'u_real': u_real_np,
        'L2_error': err_rel,
        'abs_error': err_abs
    })

    # 绘图：预测解
    plt.figure(figsize=(10, 6))
    plt.contourf(T.cpu().numpy(), X.cpu().numpy(), u_pred_np, levels=100, cmap='RdBu_r')
    plt.colorbar()
    plt.xlabel('t'); plt.ylabel('x')
    plt.title('Vanilla PINN')
    plt.tight_layout()
    plt.savefig(os.path.join(py_path, 'images', 'pred_solution.png'), dpi=300)
    plt.close()

    # 绘图：真实解
    plt.figure(figsize=(10, 6))
    plt.contourf(T.cpu().numpy(), X.cpu().numpy(), u_real_np, levels=100, cmap='RdBu_r')
    plt.colorbar()
    plt.xlabel('t'); plt.ylabel('x')
    plt.title('Exact')
    plt.tight_layout()
    plt.savefig(os.path.join(py_path, 'images', 'exact_solution.png'), dpi=300)
    plt.close()
    
    # 绘图：绝对误差
    plt.figure(figsize=(10, 6))
    plt.contourf(T.cpu().numpy(), X.cpu().numpy(),
                np.abs(u_pred_np - u_real_np), levels=100, cmap='hot_r')
    plt.colorbar()
    plt.xlabel('t'); plt.ylabel('x')
    plt.title('Absolute Error')
    plt.tight_layout()
    plt.savefig(os.path.join(py_path, 'images', 'abs_error.png'), dpi=300)
    plt.close()

    model.train()


# ── 绘制损失曲线 ──────────────────────────────────────────────────────────────
def plot_loss(total_losses, pde_losses, ic_losses, bc_losses, grad_norms):
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.yscale('log')
    plt.plot(total_losses, label='Total Loss')
    plt.plot(pde_losses,   label='PDE Loss')
    plt.plot(ic_losses,    label='IC Loss')
    plt.plot(bc_losses,    label='BC Loss')
    plt.axvline(x=ADAM_EPOCHS, linestyle='--', linewidth=1.2, color='gray')
    plt.xlabel('Iteration'); plt.ylabel('Loss')
    plt.title('Vanilla PINN Training Loss')
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'loss_standard_pinn.png'), dpi=300)
    plt.savefig(os.path.join(img_dir, 'loss_standard_pinn.pdf'), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.yscale('log')
    plt.plot(grad_norms)
    plt.xlabel('Iteration'); plt.ylabel('Gradient Norm')
    plt.grid(True); plt.tight_layout()
    plt.savefig(os.path.join(img_dir, 'grad_standard_pinn.png'), dpi=300)
    plt.savefig(os.path.join(img_dir, 'grad_standard_pinn.pdf'), dpi=300)
    plt.close()


# ── 训练主函数 ────────────────────────────────────────────────────────────────
def train():
    # 准备目录
    for d in ['data', 'model', 'images', 'verify_data']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    # 实例化模型与优化器
    model = PINN().to(device)
    adam  = torch.optim.Adam(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1,
                                max_iter=100, history_size=100,
                                line_search_fn='strong_wolfe')

    # 采样训练数据（固定，整个训练过程共用）
    x_pde, t_pde, x_ic, t_ic, u_ic, t_bc, x_bc_0, x_bc_L = sample_data()

    # 历史记录
    total_losses, pde_losses, ic_losses, bc_losses, grad_norms = [], [], [], [], []

    # ── Adam 阶段 ──────────────────────────────────────────────────────────────
    print("===== Adam 训练阶段 =====")
    model.train()
    for epoch in range(ADAM_EPOCHS):
        adam.zero_grad()
        l_pde = loss_pde(model, x_pde, t_pde)
        l_ic  = loss_ic(model, x_ic, t_ic, u_ic)
        l_bc  = loss_bc(model, x_bc_0, x_bc_L, t_bc)
        total = l_pde + l_ic + l_bc
        total.backward()

        # 梯度范数
        gn = sum(p.grad.data.norm(2).item()
                 for p in model.parameters() if p.grad is not None)
        grad_norms.append(gn)
        total_losses.append(total.item())
        pde_losses.append(l_pde.item())
        ic_losses.append(l_ic.item())
        bc_losses.append(l_bc.item())

        adam.step()

        if epoch % 2000 == 0:
            msg = (f"  [Adam] Epoch {epoch:6d} | "
                   f"Total: {total.item():.4e} | "
                   f"PDE: {l_pde.item():.4e} | "
                   f"IC: {l_ic.item():.4e} | "
                   f"BC: {l_bc.item():.4e}")
            print(msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    # ── LBFGS 阶段 ────────────────────────────────────────────────────────────
    print("===== LBFGS 训练阶段 =====")
    closure_fn = make_closure(model, lbfgs,
                              x_pde, t_pde,
                              x_ic, t_ic, u_ic,
                              t_bc, x_bc_0, x_bc_L)

    for epoch in range(LBFGS_EPOCHS):
        lbfgs.step(closure_fn)

        # 无 grad 重新计算各项损失用于记录
        with torch.no_grad():
            l_ic_  = loss_ic(model, x_ic, t_ic, u_ic)
            l_bc_  = loss_bc(model, x_bc_0, x_bc_L, t_bc)
        # PDE 损失需要 grad
        l_pde_ = loss_pde(model, x_pde, t_pde)
        total_ = l_pde_ + l_ic_ + l_bc_

        gn = sum(p.grad.data.norm(2).item()
                 for p in model.parameters() if p.grad is not None)
        grad_norms.append(gn)
        total_losses.append(total_.item())
        pde_losses.append(l_pde_.item())
        ic_losses.append(l_ic_.item())
        bc_losses.append(l_bc_.item())

        if epoch % 1000 == 0:
            msg = (f"  [LBFGS] Epoch {epoch:5d} | "
                   f"Total: {total_.item():.4e} | "
                   f"PDE: {l_pde_.item():.4e} | "
                   f"IC: {l_ic_.item():.4e} | "
                   f"BC: {l_bc_.item():.4e}")
            print(msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    # ── 保存模型 ──────────────────────────────────────────────────────────────
    torch.save(model.state_dict(),
               os.path.join(py_path, 'model', 'model_standard_pinn.pth'))
    print("模型已保存。")

    # ── 绘图与验证 ────────────────────────────────────────────────────────────
    plot_loss(total_losses, pde_losses, ic_losses, bc_losses, grad_norms)
    verify(model)


# ── 入口 ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    start = time.time()
    train()
    elapsed = (time.time() - start) / 3600
    msg = f"===== 训练完成 =====\n总训练时间: {elapsed:.2f} 小时"
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")