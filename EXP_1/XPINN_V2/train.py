import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import scipy.io

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

# 日志
log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'xpinn_log.txt')
with open(log_file, 'w', encoding='utf-8') as f:
    f.write('XPINN 训练日志\n')

def log(msg):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

# 随机种子
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f'使用设备: {device}')

# 物理参数
BETA  = 1.0
T_END = 100.0

# 域分解：时间方向切分为 N_SD 个子域
N_SD     = 10
T_BOUNDS = [k * 10.0 for k in range(N_SD + 1)]

# 采样点数，和 SI-PINN 保持一致
N_PDE = 2000
N_IC  = 2000
N_BC  = 2000
N_IF  = 1000

# W_IF_U=20、W_IF_R=1 对齐论文
W_DATA = 1.0
W_PDE  = 1.0
W_IF_R = 1.0
W_IF_U = 20.0

# 训练参数，和 SI-PINN 保持一致
LR           = 1e-3
ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000


# 网络结构与 SI-PINN 完全一致：2->60x7->1，固定 Tanh，无自适应激活
class SubNet(nn.Module):
    def __init__(self, hidden=60, depth=7):
        super().__init__()
        layers = []
        layers.append(nn.Linear(2, hidden))
        layers.append(nn.Tanh())
        for _ in range(depth):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.Tanh())
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


# PDE 残差：F(u) = u_t + beta * u_x
def pde_residual(model, x, t):
    u     = model(x, t)
    du_dt = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    du_dx = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    return du_dt + BETA * du_dx

def mse_pde(model, x, t):
    return torch.mean(pde_residual(model, x, t) ** 2)

def mse_data(model, x, t, u_true):
    return torch.mean((model(x, t) - u_true) ** 2)

def mse_bc(model, x0, x2pi, t):
    return torch.mean((model(x0, t) - model(x2pi, t)) ** 2)


# 预计算所有界面的共享张量
# fi、uavg 作为共享张量被相邻子域引用，梯度双向流动
def compute_all_interface_tensors(models, interfaces):
    iface = {}
    for k in range(N_SD - 1):
        x_if, t_if = interfaces[k]

        # 平均解项，梯度双向流动，不 detach
        u_left  = models[k](x_if, t_if)
        u_right = models[k + 1](x_if, t_if)
        u_avg   = (u_left + u_right) / 2.0

        # 残差连续项，两侧各自独立张量避免 grad_fn 冲突
        x_l = x_if.detach().requires_grad_(True)
        t_l = t_if.detach().requires_grad_(True)
        x_r = x_if.detach().requires_grad_(True)
        t_r = t_if.detach().requires_grad_(True)
        F_left  = pde_residual(models[k],     x_l, t_l)
        F_right = pde_residual(models[k + 1], x_r, t_r)
        fi_sq   = (F_left - F_right) ** 2

        iface[k] = {
            'u_left':  u_left,
            'u_right': u_right,
            'u_avg':   u_avg,
            'fi_sq':   fi_sq,
        }
    return iface


# 单子域损失
# PDE 残差 + IC(仅子域0) + BC + 平均解连续 + 残差连续
def compute_subdomain_loss(q, models, data, iface):
    model = models[q]
    x_pde, t_pde, x_ic, t_ic, u_ic, t_bc, x_bc_0, x_bc_L = data[q]

    l_pde = W_PDE * mse_pde(model, x_pde, t_pde)

    l_ic = torch.tensor(0.0, device=device)
    if q == 0:
        l_ic = W_DATA * mse_data(model, x_ic, t_ic, u_ic)

    l_bc = W_DATA * mse_bc(model, x_bc_0, x_bc_L, t_bc)

    l_uavg = torch.tensor(0.0, device=device)
    l_res  = torch.tensor(0.0, device=device)

    # 右界面：子域 q 负责 left 侧的 uavg，以及共享的残差连续项
    if q < N_SD - 1:
        il = iface[q]
        l_uavg = l_uavg + W_IF_U * torch.mean((il['u_left'] - il['u_avg']) ** 2)
        l_res  = l_res  + W_IF_R * torch.mean(il['fi_sq'])

    # 左界面：子域 q 负责 right 侧的 uavg，以及共享的残差连续项
    if q > 0:
        il = iface[q - 1]
        l_uavg = l_uavg + W_IF_U * torch.mean((il['u_right'] - il['u_avg']) ** 2)
        l_res  = l_res  + W_IF_R * torch.mean(il['fi_sq'])

    loss = l_pde + l_ic + l_bc + l_uavg + l_res

    parts = {
        'total': loss.item(),
        'pde':   l_pde.item(),
        'ic':    l_ic.item(),
        'bc':    l_bc.item(),
        'uavg':  l_uavg.item(),
        'res':   l_res.item(),
    }
    return loss, parts


# 数据采样
def sample_subdomain(q):
    t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]

    x_pde = (2 * np.pi * torch.rand(N_PDE, 1)).to(device)
    t_pde = (t_lo + (t_hi - t_lo) * torch.rand(N_PDE, 1)).to(device)
    x_pde.requires_grad_(True)
    t_pde.requires_grad_(True)

    x_ic = t_ic = u_ic = None
    if q == 0:
        x_ic = (2 * np.pi * torch.rand(N_IC, 1)).to(device)
        t_ic = torch.zeros(N_IC, 1, device=device)
        u_ic = torch.sin(x_ic)

    t_bc   = (t_lo + (t_hi - t_lo) * torch.rand(N_BC, 1)).to(device)
    x_bc_0 = torch.zeros(N_BC, 1, device=device)
    x_bc_L = 2 * np.pi * torch.ones(N_BC, 1, device=device)

    return x_pde, t_pde, x_ic, t_ic, u_ic, t_bc, x_bc_0, x_bc_L

def sample_interface(q):
    t_val = T_BOUNDS[q + 1]
    x_if  = (2 * np.pi * torch.rand(N_IF, 1)).to(device)
    t_if  = torch.full((N_IF, 1), t_val, device=device)
    return x_if, t_if

# 验证并保存数据，不绘图
def verify_and_save(models):
    for m in models:
        m.eval()

    N_v = 500
    x_v = torch.linspace(0, 2 * np.pi, N_v, device=device)
    t_v = torch.linspace(0, T_END, N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    X_flat = X.reshape(-1, 1)
    T_flat = T.reshape(-1, 1)

    # 按子域拼接预测值
    u_pred = torch.zeros(N_v * N_v, 1, device=device)
    with torch.no_grad():
        for q in range(N_SD):
            t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]
            if q < N_SD - 1:
                mask = ((T_flat >= t_lo) & (T_flat < t_hi)).squeeze()
            else:
                mask = ((T_flat >= t_lo) & (T_flat <= t_hi)).squeeze()
            if mask.any():
                u_pred[mask] = models[q](X_flat[mask], T_flat[mask])

    u_real    = torch.sin(X_flat - BETA * T_flat)
    u_pred_np = u_pred.cpu().numpy().reshape(N_v, N_v)
    u_real_np = u_real.cpu().numpy().reshape(N_v, N_v)

    err_abs = np.mean(np.abs(u_pred_np - u_real_np))
    err_rel = (np.linalg.norm((u_pred_np - u_real_np).flatten(), 2)
            / np.linalg.norm(u_real_np.flatten(), 2))
    log(f'全局时域相对误差: {err_rel:.4e}  绝对误差: {err_abs:.4e}')

    verify_dir = os.path.join(py_path, 'verify_data')
    os.makedirs(verify_dir, exist_ok=True)
    scipy.io.savemat(os.path.join(verify_dir, 'xpinn_verify.mat'), {
        'x':        x_v.cpu().numpy(),
        't':        t_v.cpu().numpy(),
        'u_pred':   u_pred_np,
        'u_real':   u_real_np,
        'L2_error': err_rel,
        'abs_error':err_abs,
        'T_BOUNDS': np.array(T_BOUNDS),
    })
    log('验证数据已保存至 verify_data/xpinn_verify.mat')

    for m in models:
        m.train()


# 主训练函数
def train():
    for d in ['logs', 'images', 'verify_data', 'model']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    # 所有子域使用相同的网络结构，和原始 SI-PINN 保持一致
    models = [SubNet(hidden=60, depth=7).to(device) for _ in range(N_SD)]

    # 每个子域独立优化器，对齐 SI-PINN 顺序更新方式
    adam_opts = [torch.optim.Adam(models[q].parameters(), lr=LR)
                for q in range(N_SD)]
    lbfgs_opts = [
        torch.optim.LBFGS(models[q].parameters(), lr=1,
                        max_iter=100, history_size=100,
                        line_search_fn='strong_wolfe')
        for q in range(N_SD)
    ]

    data       = [sample_subdomain(q) for q in range(N_SD)]
    interfaces = [sample_interface(q) for q in range(N_SD - 1)]

    history = {key: [[] for _ in range(N_SD)]
            for key in ['total', 'pde', 'ic', 'bc', 'uavg', 'res']}

    # Adam 阶段
    log('===== Adam 训练阶段 =====')
    for epoch in range(ADAM_EPOCHS):
        for q in range(N_SD):
            adam_opts[q].zero_grad()
            # 每个子域更新前重新建图，避免上一步 step 修改参数后图失效
            iface = compute_all_interface_tensors(models, interfaces)
            loss_q, parts = compute_subdomain_loss(q, models, data, iface)
            loss_q.backward()
            adam_opts[q].step()

            for key in history:
                history[key][q].append(parts[key])

        if epoch % 2000 == 0:
            log(f'\n  [Adam] Epoch {epoch:6d}')
            for q in range(N_SD):
                log(f'    子域{q+1:2d} | '
                    f'Total: {history["total"][q][-1]:.3e} | '
                    f'PDE: {history["pde"][q][-1]:.3e} | '
                    f'IC: {history["ic"][q][-1]:.3e} | '
                    f'BC: {history["bc"][q][-1]:.3e} | '
                    f'Uavg: {history["uavg"][q][-1]:.3e} | '
                    f'Res: {history["res"][q][-1]:.3e}')

    # LBFGS 阶段
    log('\n===== LBFGS 训练阶段 =====')
    for epoch in range(LBFGS_EPOCHS):
        for q in range(N_SD):
            # 工厂函数避免 closure 中 q 的闭包问题
            def make_closure(q_inner):
                def closure():
                    lbfgs_opts[q_inner].zero_grad()
                    iface_c = compute_all_interface_tensors(models, interfaces)
                    loss_q, _ = compute_subdomain_loss(
                        q_inner, models, data, iface_c)
                    loss_q.backward()
                    return loss_q
                return closure

            lbfgs_opts[q].step(make_closure(q))

        # 每个 epoch 记录一次
        iface_rec = compute_all_interface_tensors(models, interfaces)
        for q in range(N_SD):
            _, parts = compute_subdomain_loss(q, models, data, iface_rec)
            for key in history:
                history[key][q].append(parts[key])

        if epoch % 500 == 0:
            log(f'\n  [LBFGS] Epoch {epoch:5d}')
            for q in range(N_SD):
                log(f'    子域{q+1:2d} | '
                    f'Total: {history["total"][q][-1]:.3e} | '
                    f'PDE: {history["pde"][q][-1]:.3e} | '
                    f'Uavg: {history["uavg"][q][-1]:.3e} | '
                    f'Res: {history["res"][q][-1]:.3e}')

    # 保存模型
    model_dir = os.path.join(py_path, 'model')
    for q, m in enumerate(models):
        torch.save(m.state_dict(),
                os.path.join(model_dir, f'xpinn_subnet_{q}.pth'))
    log('\n所有子网络已保存。')

    # 保存损失历史
    save_dict = {}
    for key in history:
        for q in range(N_SD):
            save_dict[f'{key}_subnet{q+1}'] = np.array(history[key][q])
    scipy.io.savemat(os.path.join(log_dir, 'loss_history.mat'), save_dict)
    log('损失历史已保存至 logs/loss_history.mat')

    # 验证并保存数据
    verify_and_save(models)


if __name__ == '__main__':
    start = time.time()
    train()
    elapsed = (time.time() - start) / 3600
    log(f'\n===== 训练完成 =====\n总训练时间: {elapsed:.2f} 小时')