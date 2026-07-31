import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import scipy.io

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

#  日志
log_dir = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'xpinn_kdv_log.txt')
with open(log_file, 'w', encoding='utf-8') as f:
    f.write('KdV XPINN 训练日志\n')

def log(msg):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

#  随机种子 & 设备
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f'使用设备: {device}')

#  物理参数
T_END   = 100.0
x_min   = 0.0
x_max   = 5.0
epsilon = 0.12      # KdV 对流系数
mu      = 8e-4      # KdV 色散系数
a       = 5         # 孤立波相移
c       = 3 / 2     # 孤立波速度

#  域分解参数
N_SD     = 10                                       # 子域数量
T_BOUNDS = [k * 10.0 for k in range(N_SD + 1)]     # [0,10,20,...,100]

#  采样点数
N_PDE = 4000    # 每个子域内部 PDE 残差点
N_IC  = 4000    # 初始条件点（仅子域 0）
N_BC  = 4000    # 边界条件点（每个子域）
N_IF  = 1000    # 每条界面的采样点

#  损失权重
W_DATA  = 1.0   # IC / BC
W_PDE   = 1.0   # PDE 残差
W_IF_R  = 1.0   # 界面残差连续性
W_IF_U  = 1.0   # 界面平均解连续性

#  训练参数
LR            = 1e-3
ADAM_EPOCHS   = 30000
LBFGS_EPOCHS  = 5000

#  网络结构
class SubNet(nn.Module):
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
def kdv_residual(model, x, t):
    """KdV 算子 F(u) = u_t + ε u u_x + μ u_xxx，x/t 须已开启 requires_grad。"""
    u     = model(x, t)
    u_t   = torch.autograd.grad(u.sum(), t,   create_graph=True)[0]
    u_x   = torch.autograd.grad(u.sum(), x,   create_graph=True)[0]
    u_xx  = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    u_xxx = torch.autograd.grad(u_xx.sum(), x,create_graph=True)[0]
    return u_t + epsilon * u * u_x + mu * u_xxx

def mse_pde(model, x, t):
    return torch.mean(kdv_residual(model, x, t) ** 2)

def mse_data(model, x, t, u_true):
    return torch.mean((model(x, t) - u_true) ** 2)

def mse_bc(model, t_bc):
    """Dirichlet 边界：解析解给值（与原始代码一致）"""
    x_l = torch.zeros_like(t_bc)
    x_r = x_max * torch.ones_like(t_bc)
    u_l_true = analytical_solution(x_l, t_bc)
    u_r_true = analytical_solution(x_r, t_bc)
    return (torch.mean((model(x_l, t_bc) - u_l_true) ** 2)
          + torch.mean((model(x_r, t_bc) - u_r_true) ** 2))

#  数据采样
def sample_subdomain(q):
    t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]

    x_pde = (x_max * torch.rand(N_PDE, 1)).to(device)
    t_pde = (t_lo + (t_hi - t_lo) * torch.rand(N_PDE, 1)).to(device)
    x_pde.requires_grad_(True)
    t_pde.requires_grad_(True)

    # 初始条件（仅子域 0，t=0）
    x_ic = t_ic = u_ic = None
    if q == 0:
        x_ic = (x_max * torch.rand(N_IC, 1)).to(device)
        t_ic = torch.zeros(N_IC, 1, device=device)
        u_ic = analytical_solution(x_ic, t_ic)

    # 边界条件（当前子域时间范围内随机 t）
    t_bc = (t_lo + (t_hi - t_lo) * torch.rand(N_BC, 1)).to(device)

    return x_pde, t_pde, x_ic, t_ic, u_ic, t_bc

def sample_interface(q):
    """界面 q 固定在 t = T_BOUNDS[q+1]。"""
    t_val = T_BOUNDS[q + 1]
    x_if  = (x_max * torch.rand(N_IF, 1)).to(device)
    t_if  = torch.full((N_IF, 1), t_val, device=device)
    return x_if, t_if

#  界面共享张量（每个 epoch/step 调用一次）
def compute_all_interface_tensors(models, interfaces):
    """
    预先计算所有界面的共享中间张量，供左右子域各引用一次。
    """
    iface = {}
    for k in range(N_SD - 1):
        x_if, t_if = interfaces[k]

        u_left  = models[k](x_if, t_if)
        u_right = models[k + 1](x_if, t_if)
        u_avg   = (u_left + u_right) / 2.0

        # 分别克隆 requires_grad 版本用于 KdV 残差（需要高阶导数）
        x_l = x_if.detach().requires_grad_(True)
        t_l = t_if.detach().requires_grad_(True)
        x_r = x_if.detach().requires_grad_(True)
        t_r = t_if.detach().requires_grad_(True)
        F_left  = kdv_residual(models[k],     x_l, t_l)
        F_right = kdv_residual(models[k + 1], x_r, t_r)
        fi_sq   = (F_left - F_right) ** 2

        iface[k] = {
            'u_left':  u_left,
            'u_right': u_right,
            'u_avg':   u_avg,
            'fi_sq':   fi_sq,
        }
    return iface

#  子域损失
def compute_subdomain_loss(q, models, data, iface):
    model = models[q]
    x_pde, t_pde, x_ic, t_ic, u_ic, t_bc = data[q]

    # PDE 残差
    l_pde = W_PDE * mse_pde(model, x_pde, t_pde)

    # 初始条件（仅子域 0）
    l_ic = torch.tensor(0.0, device=device)
    if q == 0:
        l_ic = W_DATA * mse_data(model, x_ic, t_ic, u_ic)

    # 边界条件
    l_bc = W_DATA * mse_bc(model, t_bc)

    l_uavg = torch.tensor(0.0, device=device)
    l_res  = torch.tensor(0.0, device=device)

    # 右界面（界面 q，位于 T_BOUNDS[q+1]），q 负责 left 侧
    if q < N_SD - 1:
        il = iface[q]
        l_uavg = l_uavg + W_IF_U * torch.mean((il['u_left'] - il['u_avg']) ** 2)
        l_res  = l_res  + W_IF_R * torch.mean(il['fi_sq'])

    # 左界面（界面 q-1，位于 T_BOUNDS[q]），q 负责 right 侧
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

#  验证 & 可视化
def figsize(scale, nplots=1):
    fig_width_pt  = 390.0
    inches_per_pt = 1.0 / 72.27
    golden_mean   = (np.sqrt(5.0) - 1.0) / 2.0
    fig_width     = fig_width_pt * inches_per_pt * scale
    fig_height    = nplots * fig_width * golden_mean
    return [fig_width, fig_height]

def savefig(path_no_ext):
    plt.savefig(path_no_ext + '.pdf', bbox_inches='tight', pad_inches=0)
    plt.savefig(path_no_ext + '.png', dpi=200, bbox_inches='tight')

def plot_losses(history):
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    keys   = ['total', 'pde', 'ic', 'bc', 'uavg', 'res']
    titles = ['Total Loss', 'PDE Loss', 'IC Loss',
            'BC Loss', 'Uavg Interface', 'Residual Interface']

    fig, axes = plt.subplots(2, 3, figsize=figsize(2.0, 2))
    axes = axes.flatten()
    for ax, key, title in zip(axes, keys, titles):
        for q in range(N_SD):
            ax.plot(history[key][q], label=f'Sub-Net {q+1}',
                    linewidth=0.8, alpha=0.85)
        ax.axvline(x=ADAM_EPOCHS, color='gray', linestyle='--', linewidth=0.8)
        ax.set_yscale('log')
        ax.set_title(title, fontsize=9)
        ax.set_xlabel('iterations', fontsize=8)
        ax.set_ylabel('Loss', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=5, ncol=2)
    plt.tight_layout()
    savefig(os.path.join(img_dir, 'xpinn_kdv_loss'))
    plt.close()
    log('损失曲线已保存')

def verify_and_plot(models):
    for m in models:
        m.eval()

    N_v = 500
    x_v = torch.linspace(x_min, x_max, N_v, device=device)
    t_v = torch.linspace(0, T_END, N_v, device=device)
    X, T = torch.meshgrid(x_v, t_v, indexing='ij')
    X_flat = X.reshape(-1, 1)
    T_flat = T.reshape(-1, 1)

    # 按时间子域分段拼接预测
    u_pred = torch.zeros(N_v * N_v, 1, device=device)
    with torch.no_grad():
        for q in range(N_SD):
            t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]
            mask = ((T_flat >= t_lo) & (T_flat < t_hi)).squeeze()
            if q == N_SD - 1:   # 最后一段包含右端点
                mask = ((T_flat >= t_lo) & (T_flat <= t_hi)).squeeze()
            if mask.any():
                u_pred[mask] = models[q](X_flat[mask], T_flat[mask])

    u_true    = analytical_solution(X_flat, T_flat)
    u_pred_np = u_pred.cpu().numpy().reshape(N_v, N_v)
    u_true_np = u_true.cpu().numpy().reshape(N_v, N_v)
    T_np      = T.cpu().numpy()
    X_np      = X.cpu().numpy()

    err_abs = np.mean(np.abs(u_pred_np - u_true_np))
    err_rel = (np.linalg.norm((u_pred_np - u_true_np).flatten(), 2)
            / np.linalg.norm(u_true_np.flatten(), 2))
    log(f'整个时域相对误差: {err_rel:.4e}  绝对误差: {err_abs:.4e}')

    # 保存 .mat
    verify_dir = os.path.join(py_path, 'verify_data')
    os.makedirs(verify_dir, exist_ok=True)
    scipy.io.savemat(os.path.join(verify_dir, 'xpinn_kdv_verify.mat'), {
        'x': x_v.cpu().numpy(), 't': t_v.cpu().numpy(),
        'u_pred': u_pred_np, 'u_true': u_true_np,
        'L2_error': err_rel, 'abs_error': err_abs
    })

    # 绘图
    vmin, vmax = float(u_true_np.min()), float(u_true_np.max())
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=figsize(2.0))
    datasets = [u_true_np, u_pred_np, np.abs(u_pred_np - u_true_np)]
    titles   = ['$u$ (Exact)', '$u$ (XPINN)', 'Point-wise Error']
    cmaps    = ['RdBu_r', 'RdBu_r', 'hot_r']

    for ax, data_np, title, cmap in zip(axes, datasets, titles, cmaps):
        kwargs = dict(levels=100, cmap=cmap)
        if cmap == 'RdBu_r':
            kwargs.update(vmin=vmin, vmax=vmax)
        cf = ax.contourf(T_np, X_np, data_np, **kwargs)
        fig.colorbar(cf, ax=ax)
        for t_iface in T_BOUNDS[1:-1]:
            ax.axvline(x=t_iface, color='w', linestyle='--',
                    linewidth=0.6, alpha=0.7)
        ax.set_xlabel('$t$', fontsize=9)
        ax.set_ylabel('$x$', fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)

    plt.tight_layout()
    savefig(os.path.join(img_dir, 'xpinn_kdv_comparison'))
    plt.close()
    log('验证图已保存（pdf / png）')

    for m in models:
        m.train()

#  主训练函数
def train():
    for d in ['logs', 'images', 'verify_data', 'model']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    # 每个子域一个独立子网络
    models = [SubNet().to(device) for _ in range(N_SD)]

    # 独立 Adam & L-BFGS 优化器
    adam_opts = [torch.optim.Adam(models[q].parameters(), lr=LR)
                for q in range(N_SD)]
    lbfgs_opts = [
        torch.optim.LBFGS(models[q].parameters(), lr=1,
                        max_iter=100, history_size=100,
                        line_search_fn='strong_wolfe')
        for q in range(N_SD)
    ]

    # 固定训练数据 & 界面采样点
    data       = [sample_subdomain(q) for q in range(N_SD)]
    interfaces = [sample_interface(q) for q in range(N_SD - 1)]

    # 损失历史
    history = {key: [[] for _ in range(N_SD)]
            for key in ['total', 'pde', 'ic', 'bc', 'uavg', 'res']}

    # ── Adam 阶段 ────────────────────────────────────────────────────────────
    log('===== Adam 训练阶段 =====')
    for epoch in range(ADAM_EPOCHS):
        for q in range(N_SD):
            adam_opts[q].zero_grad()
            # 每个子域独立重算界面张量，保证计算图干净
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

    log('\n===== L-BFGS 训练阶段 =====')
    for epoch in range(LBFGS_EPOCHS):
        for q in range(N_SD):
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

        # 统一记录本 epoch 各子域损失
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

    model_dir = os.path.join(py_path, 'model')
    for q, m in enumerate(models):
        torch.save(m.state_dict(),
                os.path.join(model_dir, f'xpinn_kdv_subnet_{q}.pth'))
    log('\n所有子网络已保存')

    save_dict = {}
    for key in history:
        for q in range(N_SD):
            save_dict[f'{key}_subnet{q+1}'] = np.array(history[key][q])
    scipy.io.savemat(os.path.join(log_dir, 'kdv_loss_history.mat'), save_dict)
    log('损失历史已保存至 logs/kdv_loss_history.mat')

    plot_losses(history)
    verify_and_plot(models)

#  入口
if __name__ == '__main__':
    start = time.time()
    train()
    elapsed = (time.time() - start) / 3600
    log(f'\n===== 训练完成 =====\n总训练时间: {elapsed:.2f} 小时')