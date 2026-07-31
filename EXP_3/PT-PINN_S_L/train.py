import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import time
import warnings
from soap import SOAP
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

#  日志
log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file      = os.path.join(log_dir, "train_log.txt")
gradnorm_file = os.path.join(log_dir, "gradnorm_log.txt")

with open(log_file,      "w", encoding="utf-8") as f: f.write("KdV PT-PINN 训练日志\n")
with open(gradnorm_file, "w", encoding="utf-8") as f: f.write("KdV PT-PINN 梯度记录\n")

def log(msg):
    print(msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

#  随机种子 & 设备
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f"使用设备: {device}")

#  物理参数
T_end = 100.0
x_min, x_max = 0.0, 5.0
epsilon = 0.12        # KdV 对流系数
mu      = 8e-4        # KdV 色散系数
a       = 5           # 孤立波相移参数
c       = 3 / 2       # 孤立波速度

#  PT-PINN 预训练区间
#  每隔 10 扩展一次：[0,10] → [0,20] → ... → [0,90] → [0,100]
PT_INTERVALS = [10 * k for k in range(1, 11)]   # [10,20,30,...,100]
# PT_INTERVALS[-1] == T_end，最后一个就是正式训练区间

#  采样点数
N_ic  = 4000    # 初始条件
N_bc  = 4000    # 边界条件
N_pde = 4000    # PDE 配点
N_sp  = 1000    # 伪标签监督点

ADAM_EPOCHS_PRE    = 30000
LBFGS_EPOCHS_PRE   = 5000
ADAM_EPOCHS_FORMAL = 30000
LBFGS_EPOCHS_FORMAL = 5000
LOG_EVERY = 2000

#  网络结构
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(2, 60)
        self.layer2 = nn.Linear(60, 60)
        self.layer3 = nn.Linear(60, 60)
        self.layer4 = nn.Linear(60, 60)
        self.layer5 = nn.Linear(60, 60)
        self.layer6 = nn.Linear(60, 60)
        self.layer7 = nn.Linear(60, 60)
        self.layer8 = nn.Linear(60, 60)
        self.layer9 = nn.Linear(60, 1)

    def forward(self, x, t):
        inp = torch.cat([x, t], dim=1)
        h = torch.tanh(self.layer1(inp))
        h = torch.tanh(self.layer2(h))
        h = torch.tanh(self.layer3(h))
        h = torch.tanh(self.layer4(h))
        h = torch.tanh(self.layer5(h))
        h = torch.tanh(self.layer6(h))
        h = torch.tanh(self.layer7(h))
        h = torch.tanh(self.layer8(h))
        return self.layer9(h)

#  解析解
def sech(x):
    return 1.0 / torch.cosh(x)

def analytical_solution(x, t):
    """u(x,t) = (c/2) sech²[ (√c/2)(5x - ct/10 - a) ]"""
    return (c / 2) * sech(
        (torch.sqrt(torch.tensor(c, dtype=torch.float32)) / 2) * (5 * x - c * t / 10 - a)
    ) ** 2

#  损失函数
def loss_pde(model, x, t):
    """KdV 残差：u_t + ε u u_x + μ u_xxx = 0"""
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u     = model(x, t)
    u_t   = torch.autograd.grad(u.sum(), t,   create_graph=True)[0]
    u_x   = torch.autograd.grad(u.sum(), x,   create_graph=True)[0]
    u_xx  = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx.sum(), x,create_graph=True)[0]
    residual = u_t + epsilon * u * u_x + mu * u_xxx
    return torch.mean(residual ** 2)

def loss_ic(model, x_ic, u_ic):
    """初始条件损失（t=0）"""
    t_ic = torch.zeros_like(x_ic)
    return torch.mean((model(x_ic, t_ic) - u_ic) ** 2)

def loss_bc(model, t_bc):
    """
    边界条件损失——使用解析解给定 Dirichlet 值
    注意：t_bc 是当前时间窗口内的绝对时间
    """
    x_l = torch.zeros_like(t_bc)
    x_r = x_max * torch.ones_like(t_bc)
    u_l_pred = model(x_l, t_bc)
    u_r_pred = model(x_r, t_bc)
    u_l_true = analytical_solution(x_l, t_bc)
    u_r_true = analytical_solution(x_r, t_bc)
    return (torch.mean((u_l_pred - u_l_true) ** 2)
          + torch.mean((u_r_pred - u_r_true) ** 2))

def loss_sp(model, x_sp, t_sp, u_sp):
    """
    伪标签监督损失（PT-PINN 核心）
    来自上一步训练好的模型在其时间域内的预测，作为当前步的软约束
    """
    return torch.mean((model(x_sp, t_sp) - u_sp) ** 2)

#  数据采样
def sample_pde(T_upper):
    x = (x_max * torch.rand(N_pde, 1)).to(device)
    t = (T_upper * torch.rand(N_pde, 1)).to(device)
    return x, t

def sample_ic():
    x  = (x_max * torch.rand(N_ic, 1)).to(device)
    u  = analytical_solution(x, torch.zeros_like(x))
    return x, u

def sample_bc(T_upper):
    t = (T_upper * torch.rand(N_bc, 1)).to(device)
    return t

def generate_sp_data(prev_model, T_prev):
    """
    用上一步训练好的模型在 [0, T_prev] 上生成伪标签。
    """
    prev_model.eval()
    x = (x_max * torch.rand(N_sp, 1)).to(device)
    t = (T_prev * torch.rand(N_sp, 1)).to(device)
    with torch.no_grad():
        u_sp = prev_model(x, t)
    prev_model.train()
    return x, t, u_sp

#  LBFGS 闭包
def make_closure(model, optimizer,
                x_pde, t_pde,
                x_ic,  u_ic,
                t_bc,
                x_sp=None, t_sp=None, u_sp=None):
    def closure():
        optimizer.zero_grad()
        lp = loss_pde(model, x_pde, t_pde)
        li = loss_ic (model, x_ic,  u_ic)
        lb = loss_bc (model, t_bc)
        total = lp + li + lb
        if x_sp is not None:
            total = total + loss_sp(model, x_sp, t_sp, u_sp)
        total.backward()
        return total
    return closure

#  单步训练（对应每个预训练区间或正式训练步）
def train_one_step(model, T_upper, step_name,
                x_sp=None, t_sp=None, u_sp=None,
                adam_epochs=ADAM_EPOCHS_PRE,
                lbfgs_epochs=LBFGS_EPOCHS_PRE):
    """
    在时间域 [0, T_upper] 上训练。
    x_sp/t_sp/u_sp：来自上一步的伪标签监督点（第1步为 None）。
    """
    model.train()
    adam  = SOAP(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1,
                            max_iter=100, history_size=100,
                            line_search_fn='strong_wolfe')

    x_ic, u_ic = sample_ic()
    t_bc        = sample_bc(T_upper)
    x_pde, t_pde = sample_pde(T_upper)

    hist = dict(total=[], pde=[], ic=[], bc=[], sp=[], grad=[])

    log(f"\n{'='*65}")
    log(f"  {step_name}  时间域 [0, {T_upper}]")
    log(f"{'='*65}")

    # ── Adam 阶段 ────────────────────────────────────────────────────────────
    for epoch in range(adam_epochs):
        adam.zero_grad()

        lp = loss_pde(model, x_pde, t_pde)
        li = loss_ic (model, x_ic,  u_ic)
        lb = loss_bc (model, t_bc)
        total = lp + li + lb

        ls = torch.tensor(0.0, device=device)
        if x_sp is not None:
            ls    = loss_sp(model, x_sp, t_sp, u_sp)
            total = total + ls

        total.backward()
        gn = sum(p.grad.data.norm(2).item()
                for p in model.parameters() if p.grad is not None)
        adam.step()

        hist['total'].append(total.item())
        hist['pde'  ].append(lp.item())
        hist['ic'   ].append(li.item())
        hist['bc'   ].append(lb.item())
        hist['sp'   ].append(ls.item())
        hist['grad' ].append(gn)

        if epoch % LOG_EVERY == 0:
            sp_str = f" | SP: {ls.item():.4e}" if x_sp is not None else ""
            log(f"  [Adam {step_name}] Epoch {epoch:6d} | "
                f"Total: {total.item():.4e} | PDE: {lp.item():.4e} | "
                f"IC: {li.item():.4e} | BC: {lb.item():.4e}{sp_str}")
            with open(gradnorm_file, "a") as f:
                f.write(f"{step_name}, Adam Epoch {epoch}, GradNorm {gn:.4e}\n")

    # ── L-BFGS 阶段 ──────────────────────────────────────────────────────────
    closure_fn = make_closure(model, lbfgs,
                            x_pde, t_pde, x_ic, u_ic, t_bc,
                            x_sp, t_sp, u_sp)
    for epoch in range(lbfgs_epochs):
        lbfgs.step(closure_fn)

        with torch.no_grad():
            li = loss_ic(model, x_ic, u_ic)
            lb = loss_bc(model, t_bc)
            ls = (loss_sp(model, x_sp, t_sp, u_sp)
                if x_sp is not None else torch.tensor(0.0, device=device))
        lp    = loss_pde(model, x_pde, t_pde)
        total = lp + li + lb + ls

        gn = sum(p.grad.data.norm(2).item()
                for p in model.parameters() if p.grad is not None)

        hist['total'].append(total.item())
        hist['pde'  ].append(lp.item())
        hist['ic'   ].append(li.item())
        hist['bc'   ].append(lb.item())
        hist['sp'   ].append(ls.item())
        hist['grad' ].append(gn)

        if epoch % (LOG_EVERY // 2) == 0:
            sp_str = f" | SP: {ls.item():.4e}" if x_sp is not None else ""
            log(f"  [LBFGS {step_name}] Epoch {epoch:6d} | "
                f"Total: {total.item():.4e} | PDE: {lp.item():.4e} | "
                f"IC: {li.item():.4e} | BC: {lb.item():.4e}{sp_str}")
            with open(gradnorm_file, "a") as f:
                f.write(f"{step_name}, LBFGS Epoch {epoch}, GradNorm {gn:.4e}\n")

    return hist

#  验证
def verify(model, T_upper, step_name, N_v=1000):
    model.eval()
    x_v = torch.linspace(x_min, x_max, N_v, device=device)
    t_v = torch.linspace(0,     T_upper, N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    X_flat, T_flat = X.reshape(-1, 1), T.reshape(-1, 1)

    with torch.no_grad():
        u_pred = model(X_flat, T_flat).cpu().numpy()
    u_true = analytical_solution(X_flat, T_flat).cpu().numpy()

    L2  = np.linalg.norm(u_pred - u_true) / np.linalg.norm(u_true)
    MAE = np.mean(np.abs(u_pred - u_true))

    log(f"  >> [{step_name}] [0,{T_upper}]  相对L2误差: {L2:.4e}  绝对误差: {MAE:.4e}")
    model.train()
    return L2, MAE

#  保存工具函数
def save_loss(hist, step_tag, adam_epochs):
    d = os.path.join(py_path, 'plot_loss_data')
    os.makedirs(d, exist_ok=True)
    scipy.io.savemat(
        os.path.join(d, f'loss_{step_tag}.mat'),
        {k: np.array(v) for k, v in hist.items()}
    )

def save_model(model, filename):
    d = os.path.join(py_path, 'model')
    os.makedirs(d, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(d, filename))

def save_prediction(model, T_upper, step_tag, N_v=1000):
    """保存当前步的预测结果"""
    model.eval()
    x_v = torch.linspace(x_min, x_max, N_v, device=device)
    t_v = torch.linspace(0,T_upper, 100, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    with torch.no_grad():
        u = model(X.reshape(-1,1), T.reshape(-1,1))
    scipy.io.savemat(
        os.path.join(py_path, 'data', f'pred_{step_tag}.mat'),
        {'x': x_v.cpu().numpy(),
        't': t_v.cpu().numpy(),
        'u': u.cpu().numpy().reshape(N_v, 100)}
    )
    model.train()

#  最终可视化
def plot_final(model):
    model.eval()
    N_v = 500
    x_v = torch.linspace(x_min, x_max, N_v, device=device)
    t_v = torch.linspace(0,     T_end,  N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    X_flat, T_flat = X.reshape(-1,1), T.reshape(-1,1)

    with torch.no_grad():
        u_pred = model(X_flat, T_flat).reshape(N_v, N_v).cpu().numpy()
    u_true = analytical_solution(X_flat, T_flat).reshape(N_v, N_v).cpu().numpy()

    T_np = T.cpu().numpy()
    X_np = X.cpu().numpy()
    vmin, vmax = u_true.min(), u_true.max()

    fig, axes = plt.subplots(1, 3, figsize=(10, 6))

    for ax, data, title in zip(axes,
                                [u_true, u_pred, np.abs(u_pred - u_true)],
                                ['Exact', 'PT-PINN', 'Absolute Error']):
        if title == 'Absolute Error':
            cf = ax.contourf(T_np, X_np, data, levels=100, cmap='hot_r')
        else:
            cf = ax.contourf(T_np, X_np, data, levels=100,
                             cmap='RdBu_r', vmin=vmin, vmax=vmax)
        fig.colorbar(cf, ax=ax)
        ax.set_title(title); ax.set_xlabel('t'); ax.set_ylabel('x')

    plt.tight_layout()
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)
    plt.savefig(os.path.join(img_dir, 'KdV_PT_PINN_comparison.png'), dpi=300)
    plt.savefig(os.path.join(img_dir, 'KdV_PT_PINN_comparison.pdf'))
    plt.close()
    log("最终对比图已保存")
    model.train()

#  主函数
def main():
    for d in ['data', 'model', 'images', 'plot_loss_data', 'verify_data', 'logs']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    start_time = time.time()
    log("\n" + "="*65)
    log("  KdV PT-PINN 开始训练（Algorithm 2 结构）")
    log(f"  预训练区间序列: {PT_INTERVALS}")
    log(f"  最终正式训练域: [0, {T_end}]")
    log("="*65)

    # ──────────────────────────────────────────────────────────────────────────
    # 第 1 步预训练：[0, T1]，随机初始化，无伪标签监督
    # ──────────────────────────────────────────────────────────────────────────
    T1    = PT_INTERVALS[0]
    model = PINN().to(device)

    step_name = f"Pre-1_[0,{T1}]"
    hist = train_one_step(
        model, T1, step_name,
        x_sp=None, t_sp=None, u_sp=None,
        adam_epochs=ADAM_EPOCHS_PRE, lbfgs_epochs=LBFGS_EPOCHS_PRE
    )
    save_loss(hist, f"pre1_0_{T1}", ADAM_EPOCHS_PRE)
    save_model(model, f"model_pre1_0_{T1}.pth")
    save_prediction(model, T1, f"0_{T1}")
    verify(model, T1, step_name)

    # 第 2~K 步预训练：[0, T2], ..., [0, T_{K-1}]
    # 每步：用上一步模型生成伪标签 → 扩大时间域继续训练（同一模型参数热启动）
    # PT_INTERVALS 最后一项 == T_end，作为正式训练步，单独处理
    pre_intervals = PT_INTERVALS[:-1]   # [10,20,...,90]

    for k, T_k in enumerate(pre_intervals[1:], start=2):
        T_prev    = pre_intervals[k - 2]    # 上一步的时间上界
        step_name = f"Pre-{k}_[0,{T_k}]"

        # 生成来自上一步预测模型的伪标签（在上一步时间域内均匀随机采样）
        x_sp, t_sp, u_sp = generate_sp_data(model, T_prev)

        # 热启动：复用上一步参数继续优化
        hist = train_one_step(
            model, T_k, step_name,
            x_sp=x_sp, t_sp=t_sp, u_sp=u_sp,
            adam_epochs=ADAM_EPOCHS_PRE, lbfgs_epochs=LBFGS_EPOCHS_PRE
        )
        save_loss(hist, f"pre{k}_0_{T_k}", ADAM_EPOCHS_PRE)
        save_model(model, f"model_pre{k}_0_{T_k}.pth")
        save_prediction(model, T_k, f"0_{T_k}")
        verify(model, T_k, step_name)

    # 正式训练步：[0, T_end=100]
    # 使用最后一次预训练（[0,90]）的模型参数和伪标签热启动
    T_last    = pre_intervals[-1]   # 90
    x_sp, t_sp, u_sp = generate_sp_data(model, T_last)

    step_name = f"Formal_[0,{int(T_end)}]"
    hist = train_one_step(
        model, T_end, step_name,
        x_sp=x_sp, t_sp=t_sp, u_sp=u_sp,
        adam_epochs=ADAM_EPOCHS_FORMAL, lbfgs_epochs=LBFGS_EPOCHS_FORMAL
    )
    save_loss(hist, f"formal_0_{int(T_end)}", ADAM_EPOCHS_FORMAL)
    save_model(model, "model_PT_PINN_KdV_final.pth")
    save_prediction(model, T_end, f"0_{int(T_end)}")
    L2, MAE = verify(model, T_end, step_name)

    # 最终可视化 & 保存
    plot_final(model)

    N_v = 1000
    model.eval()
    x_v = torch.linspace(x_min, x_max, N_v, device=device).reshape(-1,1)
    t_v = torch.linspace(0,     T_end,  N_v, device=device).reshape(-1,1)
    X, T = torch.meshgrid(x_v.squeeze(), t_v.squeeze(), indexing='ij')
    with torch.no_grad():
        u_pred = model(X.reshape(-1,1), T.reshape(-1,1)).reshape(N_v, N_v)
    u_true = analytical_solution(X.reshape(-1,1), T.reshape(-1,1)).reshape(N_v, N_v)
    scipy.io.savemat(
        os.path.join(py_path, 'verify_data', 'verify_PT_PINN_KdV.mat'),
        {'x':       x_v.cpu().numpy(),
        't':       t_v.cpu().numpy(),
        'u_pred':  u_pred.cpu().numpy(),
        'u_true':  u_true.cpu().numpy(),
        'L2_error': L2,
        'abs_error': MAE}
    )

    elapsed = (time.time() - start_time) / 3600
    log(f"\n===== KdV PT-PINN 训练完成 =====\n总时间: {elapsed:.2f} 小时")


if __name__ == "__main__":
    plt.rcParams['font.family'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    main()