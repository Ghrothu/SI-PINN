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

log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_log.txt")
with open(log_file, "w", encoding="utf-8") as f:
    f.write("PT-PINN 训练日志开始\n")

def log(msg):
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

T_end = 100.0   # 总时间
beta  = 1.0     # 对流系数

PT_INTERVALS = [10 * k for k in range(1, 10)]   # [10,20,...,90]

N_ic  = 2000     # 初始条件点
N_bc  = 2000     # 边界条件点
N_pde = 2000    # PDE残差点（每个时间段内）
N_sp  = 1000    # 额外监督点（来自上一步预测）

ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000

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

def loss_pde(model, x, t):
    """PDE残差：u_t + β * u_x = 0"""
    u = model(x, t)
    du_dt = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    du_dx = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    return torch.mean((du_dt + beta * du_dx) ** 2)

def loss_ic(model, x, t, u_true):
    """初始条件：u(x,0) = sin(x)"""
    return torch.mean((model(x, t) - u_true) ** 2)

def loss_bc(model, x0, x2pi, t):
    """周期边界条件：u(0,t) = u(2π,t)"""
    return torch.mean((model(x0, t) - model(x2pi, t)) ** 2)

def loss_sp(model, x, t, u_ref):
    """额外监督损失（来自上一步预训练的伪标签，论文公式3.3）"""
    return torch.mean((model(x, t) - u_ref) ** 2)

def sample_pde_points(T_upper):
    """在 [0,2π] x [0, T_upper] 内随机采样PDE残差点"""
    x = (2 * np.pi * torch.rand(N_pde, 1)).to(device)
    t = (T_upper   * torch.rand(N_pde, 1)).to(device)
    x.requires_grad_(True)
    t.requires_grad_(True)
    return x, t

def sample_bc_points(T_upper):
    t  = (T_upper * torch.rand(N_bc, 1)).to(device)
    x0 = torch.zeros(N_bc, 1, device=device)
    xL = (2 * np.pi * torch.ones(N_bc, 1)).to(device)
    return x0, xL, t

def sample_ic_points():
    x = (2 * np.pi * torch.rand(N_ic, 1)).to(device)
    t = torch.zeros(N_ic, 1, device=device)
    u = torch.sin(x)
    return x, t, u

def generate_sp_data(prev_model, T_sp):
    """
    用上一步训练好的模型在 [0,2π] x [0, T_sp] 内生成伪标签（额外监督点）
    对应论文公式(3.4): τ_sp = {(X_i,t_i, u_θp(X_i,t_i))}
    """
    prev_model.eval()
    x = (2 * np.pi * torch.rand(N_sp, 1)).to(device)
    t = (T_sp       * torch.rand(N_sp, 1)).to(device)
    with torch.no_grad():
        u_ref = prev_model(x, t)
    prev_model.train()
    return x, t, u_ref

def make_closure(model, optimizer,
                x_pde, t_pde,
                x_ic, t_ic, u_ic,
                x_bc0, xbcL, t_bc,
                x_sp=None, t_sp=None, u_sp=None):
    def closure():
        optimizer.zero_grad()
        x_pde.requires_grad_(True)
        t_pde.requires_grad_(True)
        l_pde = loss_pde(model, x_pde, t_pde)
        l_ic  = loss_ic(model, x_ic, t_ic, u_ic)
        l_bc  = loss_bc(model, x_bc0, xbcL, t_bc)
        total = l_pde + l_ic + l_bc
        if x_sp is not None:
            total = total + loss_sp(model, x_sp, t_sp, u_sp)
        total.backward()
        return total
    return closure

def train_one_step(model, T_upper, step_name,
                x_sp=None, t_sp=None, u_sp=None,
                adam_epochs=ADAM_EPOCHS, lbfgs_epochs=LBFGS_EPOCHS):
    """
    在时间域 [0, T_upper] 上训练模型（含残差重采样）
    x_sp, t_sp, u_sp: 来自上一步的额外监督数据
    """
    model.train()
    adam  = torch.optim.Adam(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1,
                            max_iter=100, history_size=100,
                            line_search_fn='strong_wolfe')

    # 固定数据
    x_ic, t_ic, u_ic   = sample_ic_points()
    x_bc0, xbcL, t_bc  = sample_bc_points(T_upper)
    x_pde, t_pde        = sample_pde_points(T_upper)

    total_losses, pde_losses, ic_losses, bc_losses, sp_losses, grad_norms = [], [], [], [], [], []

    log(f"\n{'='*60}")
    log(f"  {step_name}  时间域 [0, {T_upper}]")
    log(f"{'='*60}")

    #  Adam 阶段
    for epoch in range(adam_epochs):

        adam.zero_grad()
        l_pde_ = loss_pde(model, x_pde, t_pde)
        l_ic_  = loss_ic(model, x_ic, t_ic, u_ic)
        l_bc_  = loss_bc(model, x_bc0, xbcL, t_bc)
        total  = l_pde_ + l_ic_ + l_bc_

        l_sp_ = torch.tensor(0.0)
        if x_sp is not None:
            l_sp_ = loss_sp(model, x_sp, t_sp, u_sp)
            total = total + l_sp_

        total.backward()
        gn = sum(p.grad.data.norm(2).item()
                for p in model.parameters() if p.grad is not None)
        adam.step()

        total_losses.append(total.item())
        pde_losses.append(l_pde_.item())
        ic_losses.append(l_ic_.item())
        bc_losses.append(l_bc_.item())
        sp_losses.append(l_sp_.item() if x_sp is not None else 0.0)
        grad_norms.append(gn)

        if epoch % 1000 == 0:
            msg = (f"  [Adam {step_name}] Epoch {epoch:5d} | "
                    f"Total: {total.item():.4e} | PDE: {l_pde_.item():.4e} | "
                    f"IC: {l_ic_.item():.4e} | BC: {l_bc_.item():.4e}" +
                    (f" | SP: {l_sp_.item():.4e}" if x_sp is not None else ""))
            log(msg)

    # ── LBFGS 阶段 ────────────────────────────────────────────────────────────
    closure_fn = make_closure(model, lbfgs,
                                x_pde, t_pde,
                                x_ic, t_ic, u_ic,
                                x_bc0, xbcL, t_bc,
                                x_sp, t_sp, u_sp)
    for epoch in range(lbfgs_epochs):
        lbfgs.step(closure_fn)

        with torch.no_grad():
            l_ic_  = loss_ic(model, x_ic, t_ic, u_ic)
            l_bc_  = loss_bc(model, x_bc0, xbcL, t_bc)
            l_sp_  = loss_sp(model, x_sp, t_sp, u_sp) if x_sp is not None else torch.tensor(0.0)
        l_pde_ = loss_pde(model, x_pde, t_pde)
        total  = l_pde_ + l_ic_ + l_bc_ + (l_sp_ if x_sp is not None else 0.0)

        gn = sum(p.grad.data.norm(2).item()
                for p in model.parameters() if p.grad is not None)

        total_losses.append(total.item())
        pde_losses.append(l_pde_.item())
        ic_losses.append(l_ic_.item())
        bc_losses.append(l_bc_.item())
        sp_losses.append(l_sp_.item() if x_sp is not None else 0.0)
        grad_norms.append(gn)

        if epoch % 500 == 0:
            msg = (f"  [LBFGS {step_name}] Epoch {epoch:5d} | "
                f"Total: {total.item():.4e} | PDE: {l_pde_.item():.4e} | "
                f"IC: {l_ic_.item():.4e} | BC: {l_bc_.item():.4e}" +
                (f" | SP: {l_sp_.item():.4e}" if x_sp is not None else ""))
            log(msg)

    return total_losses, pde_losses, ic_losses, bc_losses, sp_losses, grad_norms

def verify(model, T_upper, step_name):
    model.eval()
    N_v = 500
    x_v = torch.linspace(0, 2 * np.pi, N_v, device=device)
    t_v = torch.linspace(0, T_upper,   N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')  # (N_v, N_v)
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

    log(f"  >> [{step_name}] [0,{T_upper}]  相对L2误差: {err_rel:.4e}  绝对误差: {err_abs:.4e}")

    model.train()
    return err_rel, err_abs

def plot_loss(total_losses, pde_losses, ic_losses, bc_losses, sp_losses,
            grad_norms, step_name, adam_epochs):
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    plt.figure(figsize=(9, 4))
    plt.yscale('log')
    plt.plot(total_losses, label='Total')
    plt.plot(pde_losses,   label='PDE')
    plt.plot(ic_losses,    label='IC')
    plt.plot(bc_losses,    label='BC')
    if any(v > 0 for v in sp_losses):
        plt.plot(sp_losses, label='SP (supervised)')
    plt.axvline(x=adam_epochs, linestyle='--', linewidth=1, color='gray')
    plt.xlabel('Epoch'); plt.ylabel('Loss (log)')
    plt.title(f'Loss — {step_name}')
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(img_dir, f'loss_{step_name}.png'), dpi=120)
    plt.close()

def plot_final(model):
    """最终可视化：精确解、预测解、误差三图并排"""
    model.eval()
    N_v = 500
    x_v = torch.linspace(0, 2 * np.pi, N_v, device=device)
    t_v = torch.linspace(0, T_end,     N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    X_flat, T_flat = X.reshape(-1,1), T.reshape(-1,1)

    with torch.no_grad():
        u_pred = model(X_flat, T_flat).reshape(N_v, N_v).cpu().numpy()
    u_real = torch.sin(X - beta * T).cpu().numpy()

    T_np = T.cpu().numpy()
    X_np = X.cpu().numpy()
    vmin, vmax = u_real.min(), u_real.max()
    error = np.abs(u_pred - u_real)
    err_max = error.max()
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    # 图1：精确解
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    c1 = ax1.contourf(T_np, X_np, u_real, levels=100, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    ax1.set_title('Exact')
    ax1.set_xlabel('t')
    ax1.set_ylabel('x')
    cbar1 = fig1.colorbar(c1, ax=ax1)
    cbar1.set_ticks(np.linspace(vmin, vmax, 6))
    plt.tight_layout()
    fig1.savefig(os.path.join(img_dir, 'PT_PINN_exact.png'), dpi=300)
    fig1.savefig(os.path.join(img_dir, 'PT_PINN_exact.pdf'), dpi=300)
    plt.close(fig1)

    # 图2：预测解
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    c2 = ax2.contourf(T_np, X_np, u_pred, levels=100, cmap='RdBu_r', vmin=vmin, vmax=vmax)
    ax2.set_title('PT-PINN')
    ax2.set_xlabel('t')
    ax2.set_ylabel('x')
    cbar2 = fig2.colorbar(c2, ax=ax2)
    cbar2.set_ticks(np.linspace(vmin, vmax, 6))
    plt.tight_layout()
    fig2.savefig(os.path.join(img_dir, 'PT_PINN_pred.png'), dpi=300)
    fig2.savefig(os.path.join(img_dir, 'PT_PINN_pred.pdf'), dpi=300)
    plt.close(fig2)

    # 图3：绝对误差
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    c3 = ax3.contourf(T_np, X_np, error, levels=100, cmap='hot_r')
    ax3.set_title('Absolute Error')
    ax3.set_xlabel('t')
    ax3.set_ylabel('x')
    cbar3 = fig3.colorbar(c3, ax=ax3)
    cbar3.set_ticks(np.linspace(0, err_max, 6))
    plt.tight_layout()
    fig3.savefig(os.path.join(img_dir, 'PT_PINN_error.png'), dpi=300)
    fig3.savefig(os.path.join(img_dir, 'PT_PINN_error.pdf'), dpi=300)
    plt.close(fig3)

    log("三张热力图已分别保存至 images/ 目录")
    
    model.train()


# 主函数
def main():
    for d in ['data', 'model', 'images', 'verify_data']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    start_time = time.time()

    log("\n" + "="*60)
    log("PT-PINN 开始训练")
    log(f"预训练区间序列: {PT_INTERVALS}  →  正式训练: [0,{T_end}]")
    log("="*60)

    T1 = PT_INTERVALS[0]
    model = PINN().to(device)

    tl, pl, il, bl, sl, gl = train_one_step(
        model, T1, f"Pre-train-1_[0,{T1}]",
        x_sp=None, t_sp=None, u_sp=None)  # 第1步无额外监督
    plot_loss(tl, pl, il, bl, sl, gl, f"pre1_0_{T1}", ADAM_EPOCHS)
    verify(model, T1, f"Pre-train-1")

    torch.save(model.state_dict(),
            os.path.join(py_path, 'model', f'model_pre1_0_{T1}.pth'))

    # ── 后续预训练步：[0, T2], ..., [0, T_k] ──────────────────────────────
    for k, T_k in enumerate(PT_INTERVALS[1:], start=2):
        T_prev = PT_INTERVALS[k - 2]   # 上一步的上界

        # 生成来自上一步的额外监督点（在上一步的时间域内采样）
        x_sp, t_sp, u_sp = generate_sp_data(model, T_prev)

        # 用上一步参数初始化
        # 此处 model 已是上一步训练好的，直接继续使用

        step_name = f"Pre-train-{k}_[0,{T_k}]"
        tl, pl, il, bl, sl, gl = train_one_step(
            model, T_k, step_name,
            x_sp=x_sp, t_sp=t_sp, u_sp=u_sp)
        plot_loss(tl, pl, il, bl, sl, gl, f"pre{k}_0_{T_k}", ADAM_EPOCHS)
        verify(model, T_k, f"Pre-train-{k}")

        torch.save(model.state_dict(),
                os.path.join(py_path, 'model', f'model_pre{k}_0_{T_k}.pth'))

    T_last = PT_INTERVALS[-1]
    x_sp, t_sp, u_sp = generate_sp_data(model, T_last)

    step_name = f"Formal_[0,{int(T_end)}]"
    tl, pl, il, bl, sl, gl = train_one_step(
        model, T_end, step_name,
        x_sp=x_sp, t_sp=t_sp, u_sp=u_sp)
    plot_loss(tl, pl, il, bl, sl, gl, "formal_0_100", ADAM_EPOCHS)
    err_rel, err_abs = verify(model, T_end, "Formal")

    torch.save(model.state_dict(),
            os.path.join(py_path, 'model', 'model_PT_PINN_final.pth'))

    plot_final(model)

    N_v = 1000
    model.eval()
    x_v = torch.linspace(0, 2*np.pi, N_v, device=device)
    t_v = torch.linspace(0, T_end,   N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    with torch.no_grad():
        u_pred = model(X.reshape(-1,1), T.reshape(-1,1)).reshape(N_v,N_v)
    u_real = torch.sin(X - beta*T)
    sio.savemat(os.path.join(py_path, 'verify_data', 'verify_PT_PINN.mat'), {
        'x': x_v.cpu().numpy(),
        't': t_v.cpu().numpy(),
        'u_pred': u_pred.cpu().numpy(),
        'u_real': u_real.cpu().numpy(),
        'L2_error': err_rel,
        'abs_error': err_abs
    })

    elapsed = (time.time() - start_time) / 3600
    log(f"\n===== PT-PINN 训练完成 =====\n总时间: {elapsed:.2f} 小时")


if __name__ == "__main__":
    plt.rcParams['font.family'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    main()