import os
import torch
import torch.nn as nn
import numpy as np
import scipy.io
import time
import warnings

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

# ── 日志 ──────────────────────────────────────────────
log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file        = os.path.join(log_dir, 'train_log.txt')
gradnorm_log    = os.path.join(log_dir, 'gradnorm_log.txt')

with open(log_file, 'w', encoding='utf-8') as f:
    f.write('训练日志开始\n')

# ── 随机种子 ──────────────────────────────────────────
torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# ── 问题参数 ──────────────────────────────────────────
T    = 100          # 时间终点
N_pde      = 2000   # PDE配点数
N_ic       = 1000   # 初始条件点

# ── 训练超参数 ────────────────────────────────────────
ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000
ADAM_LR      = 1e-3

#  网络结构
class PINN(torch.nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.layer1 = torch.nn.Linear(1, 60)
        self.layer2 = torch.nn.Linear(60, 60)
        self.layer3 = torch.nn.Linear(60, 60)
        self.layer4 = torch.nn.Linear(60, 60)
        self.layer5 = torch.nn.Linear(60, 60)
        self.layer6 = torch.nn.Linear(60, 60)
        self.layer7 = torch.nn.Linear(60, 60)
        self.layer8 = torch.nn.Linear(60, 60)
        self.layer9 = torch.nn.Linear(60, 1)

    def forward(self, t):
        t = torch.tanh(self.layer1(t))
        t = torch.tanh(self.layer2(t))
        t = torch.tanh(self.layer3(t))
        t = torch.tanh(self.layer4(t))
        t = torch.tanh(self.layer5(t))
        t = torch.tanh(self.layer6(t))
        t = torch.tanh(self.layer7(t))
        t = torch.tanh(self.layer8(t))
        return self.layer9(t)

#  解析解
def analytical_solution(t):
    """u(t) = 0.1t + sin(t)，满足 u'= 0.1 + cos(t)，u(0)=0。"""
    return 0.1 * t + torch.sin(t)


# ═══════════════════════════════════════════════════════
#  损失函数
# ═══════════════════════════════════════════════════════
def loss_pde(model: PINN, t: torch.Tensor) -> torch.Tensor:
    """
    ODE 残差：u'(t) - 0.1 - cos(t) = 0
    t 必须已 requires_grad=True。
    """
    u   = model(t)
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    residual = u_t - 0.1 - torch.cos(t)
    return torch.mean(residual ** 2)


def loss_ic(model: PINN, t0: torch.Tensor, u0: float = 0.0) -> torch.Tensor:
    """初始条件损失：u(0) = 0。"""
    return torch.mean((model(t0) - u0) ** 2)


# ═══════════════════════════════════════════════════════
#  数据生成
# ═══════════════════════════════════════════════════════
def generate_data():
    # PDE 配点：在 [0, T] 上均匀随机采样
    t_pde = (T * torch.rand(N_pde, 1, device=device)).requires_grad_(True)
    # 初始条件点
    t_ic  = torch.zeros(1, 1, device=device)
    return t_pde, t_ic


# ═══════════════════════════════════════════════════════
#  L-BFGS 闭包
# ═══════════════════════════════════════════════════════
def make_closure(model, optimizer, t_pde, t_ic):
    def closure():
        optimizer.zero_grad()
        t_pde.requires_grad_(True)          # 保证每次 step 时梯度可用
        L = loss_pde(model, t_pde) + loss_ic(model, t_ic)
        L.backward()
        return L
    return closure


# ═══════════════════════════════════════════════════════
#  验证 & 保存
# ═══════════════════════════════════════════════════════
def verify_and_save(model: PINN):
    model.eval()
    with torch.no_grad():
        t_val  = torch.linspace(0, T, 2000, device=device).unsqueeze(1)
        u_pred = model(t_val).cpu().numpy().flatten()
        u_real = analytical_solution(t_val.cpu()).numpy().flatten()

    L2  = np.linalg.norm(u_real - u_pred, 2) / np.linalg.norm(u_real, 2)
    MAE = np.mean(np.abs(u_real - u_pred))
    msg = f'[验证] 区间[0,{T}]  相对L2误差: {L2:.4e}  平均绝对误差: {MAE:.4e}'
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

    # 保存预测结果
    out_dir = os.path.join(py_path, 'data')
    os.makedirs(out_dir, exist_ok=True)
    scipy.io.savemat(
        os.path.join(out_dir, f'standard_pinn_result_t_(0,{T}).mat'),
        {'t': t_val.cpu().numpy(),
         'u_pred': u_pred.reshape(-1, 1),
         'u_real': u_real.reshape(-1, 1)}
    )

    # 保存模型
    model_dir = os.path.join(py_path, 'model')
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(),
               os.path.join(model_dir, f'standard_pinn_(0,{T}).pth'))

    model.train()
    return L2, MAE


# ═══════════════════════════════════════════════════════
#  训练主函数
# ═══════════════════════════════════════════════════════
def train():
    # ── 初始化 ─────────────────────────────────────────
    model = PINN().to(device)
    t_pde, t_ic = generate_data()

    adam  = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=100,
        history_size=100,
        line_search_fn='strong_wolfe'
    )

    loss_history     = []
    pde_history      = []
    ic_history       = []
    grad_history     = []

    # ── Adam 阶段 ───────────────────────────────────────
    print('===== Adam 优化阶段 =====')
    for epoch in range(1, ADAM_EPOCHS + 1):
        adam.zero_grad()
        t_pde.requires_grad_(True)

        L_pde  = loss_pde(model, t_pde)
        L_ic   = loss_ic(model, t_ic)
        L_tot  = L_pde + L_ic
        L_tot.backward()

        # 梯度范数（backward 之后，step 之前）
        grad_norm = sum(
            p.grad.data.norm(2).item()
            for p in model.parameters()
            if p.grad is not None
        )

        adam.step()

        loss_history.append(L_tot.item())
        pde_history.append(L_pde.item())
        ic_history.append(L_ic.item())
        grad_history.append(grad_norm)

        if epoch % 1000 == 0 or epoch == 1:
            msg = (f'  Adam Epoch {epoch:6d}/{ADAM_EPOCHS} | '
                   f'Total: {L_tot.item():.4e} | '
                   f'PDE: {L_pde.item():.4e} | '
                   f'IC: {L_ic.item():.4e} | '
                   f'GradNorm: {grad_norm:.4e}')
            print(msg)
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            with open(gradnorm_log, 'a', encoding='utf-8') as f:
                f.write(f'Adam Epoch {epoch}, GradNorm {grad_norm:.4e}\n')

    # ── L-BFGS 阶段 ─────────────────────────────────────
    print('===== L-BFGS 优化阶段 =====')
    closure_fn = make_closure(model, lbfgs, t_pde, t_ic)

    for epoch in range(1, LBFGS_EPOCHS + 1):
        lbfgs.step(closure_fn)

        # 重新计算损失（用于日志，不建图）
        with torch.no_grad():
            t_pde.requires_grad_(False)
            u_tmp   = model(t_pde)
        t_pde.requires_grad_(True)
        L_pde  = loss_pde(model, t_pde)
        L_ic   = loss_ic(model, t_ic)
        L_tot  = L_pde + L_ic

        grad_norm = sum(
            p.grad.data.norm(2).item()
            for p in model.parameters()
            if p.grad is not None
        )

        loss_history.append(L_tot.item())
        pde_history.append(L_pde.item())
        ic_history.append(L_ic.item())
        grad_history.append(grad_norm)

        if epoch % 1000 == 0 or epoch == 1:
            msg = (f'  LBFGS Epoch {epoch:6d}/{LBFGS_EPOCHS} | '
                   f'Total: {L_tot.item():.4e} | '
                   f'PDE: {L_pde.item():.4e} | '
                   f'IC: {L_ic.item():.4e} | '
                   f'GradNorm: {grad_norm:.4e}')
            print(msg)
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(msg + '\n')
            with open(gradnorm_log, 'a', encoding='utf-8') as f:
                f.write(f'LBFGS Epoch {epoch}, GradNorm {grad_norm:.4e}\n')

    # ── 保存损失曲线数据 ────────────────────────────────
    plot_dir = os.path.join(py_path, 'plot_loss_data', 'standard_pinn')
    os.makedirs(plot_dir, exist_ok=True)
    scipy.io.savemat(
        os.path.join(plot_dir, 'full_loss_data.mat'),
        {'total_losses'  : np.array(loss_history),
         'pde_losses'    : np.array(pde_history),
         'ic_losses'     : np.array(ic_history),
         'gradient_norms': np.array(grad_history)}
    )

    # ── 验证 ────────────────────────────────────────────
    verify_and_save(model)


# ═══════════════════════════════════════════════════════
#  入口
# ═══════════════════════════════════════════════════════
def main():
    for d in ['data', 'model', 'images', 'plot_loss_data', 'logs']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    start = time.time()
    train()
    elapsed = (time.time() - start) / 3600
    msg = f'===== 训练完成 =====\n总训练时间: {elapsed:.4f} 小时'
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


if __name__ == '__main__':
    main()