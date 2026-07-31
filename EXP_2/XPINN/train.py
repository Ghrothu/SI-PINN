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
log_dir  = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)

log_file = os.path.join(log_dir, 'xpinn_ode_log.txt')
with open(log_file, 'w', encoding='utf-8') as f:
    f.write('XPINN ODE 训练日志\n')

def log(msg):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f'使用设备: {device}')

T_END = 100.0

N_SD     = 10
T_BOUNDS = [k * 10.0 for k in range(N_SD + 1)]   # [0,10,20,...,100]

N_PDE = 2000
N_IC  = 1000
N_IF  = 1000

W_DATA  = 1.0
W_PDE   = 1.0
W_IF_R  = 1.0
W_IF_U  = 20.0

LR           = 1e-3
ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000

class SubNet(torch.nn.Module):
    def __init__(self):
        super(SubNet, self).__init__()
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

def analytical(t: torch.Tensor) -> torch.Tensor:
    return 0.1 * t + torch.sin(t)

def ode_residual(model: SubNet, t: torch.Tensor) -> torch.Tensor:
    u   = model(t)
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    return u_t - 0.1 - torch.cos(t)

def mse_pde(model, t):
    return torch.mean(ode_residual(model, t) ** 2)

def mse_ic(model, t0):
    return torch.mean(model(t0) ** 2)

def compute_all_interface_tensors(models, interfaces):
    iface = {}
    for k in range(N_SD - 1):
        t_if = interfaces[k]
        u_left  = models[k](t_if)
        u_right = models[k + 1](t_if)
        u_avg   = (u_left + u_right) / 2.0
        t_l = t_if.detach().requires_grad_(True)
        t_r = t_if.detach().requires_grad_(True)
        F_left  = ode_residual(models[k],     t_l)
        F_right = ode_residual(models[k + 1], t_r)
        fi_sq   = (F_left - F_right) ** 2
        iface[k] = {
            'u_left':  u_left,
            'u_right': u_right,
            'u_avg':   u_avg,
            'fi_sq':   fi_sq,
        }
    return iface

def compute_subdomain_loss(q, models, data, iface):
    model = models[q]
    t_pde, t_ic = data[q]
    l_pde = W_PDE * mse_pde(model, t_pde)
    l_ic = torch.tensor(0.0, device=device)
    if q == 0:
        l_ic = W_DATA * mse_ic(model, t_ic)
    l_uavg = torch.tensor(0.0, device=device)
    l_res  = torch.tensor(0.0, device=device)
    if q < N_SD - 1:
        il = iface[q]
        l_uavg = l_uavg + W_IF_U * torch.mean((il['u_left'] - il['u_avg']) ** 2)
        l_res  = l_res  + W_IF_R * torch.mean(il['fi_sq'])
    if q > 0:
        il = iface[q - 1]
        l_uavg = l_uavg + W_IF_U * torch.mean((il['u_right'] - il['u_avg']) ** 2)
        l_res  = l_res  + W_IF_R * torch.mean(il['fi_sq'])
    loss = l_pde + l_ic + l_uavg + l_res
    parts = {
        'total': loss.item(),
        'pde':   l_pde.item(),
        'ic':    l_ic.item(),
        'uavg':  l_uavg.item(),
        'res':   l_res.item(),
    }
    return loss, parts

def sample_subdomain(q):
    t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]
    t_pde = (t_lo + (t_hi - t_lo) * torch.rand(N_PDE, 1, device=device)
            ).requires_grad_(True)
    t_ic = None
    if q == 0:
        t_ic = torch.zeros(N_IC, 1, device=device)
    return t_pde, t_ic

def sample_interface(q):
    t_val = T_BOUNDS[q + 1]
    return torch.full((N_IF, 1), t_val, device=device)


# 保存所有绘图数据
def save_plot_data(models, history):
    for m in models:
        m.eval()

    verify_dir = os.path.join(py_path, 'verify_data')
    os.makedirs(verify_dir, exist_ok=True)

    N_v   = 5000
    N_sub = 500   # 每个子域单独评估的点数

    t_all = torch.linspace(0, T_END, N_v, device=device).unsqueeze(1)
    u_pred_all = torch.zeros(N_v, 1, device=device)
    with torch.no_grad():
        for q in range(N_SD):
            t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]
            mask = ((t_all >= t_lo) & (t_all <= t_hi)).squeeze()
            # 相邻子域重叠边界只取左侧，最后子域取右端点
            if q < N_SD - 1:
                mask = ((t_all >= t_lo) & (t_all < t_hi)).squeeze()
            if mask.any():
                u_pred_all[mask] = models[q](t_all[mask])
    u_real_all = analytical(t_all)

    u_pred_np = u_pred_all.cpu().numpy().flatten()
    u_real_np = u_real_all.cpu().numpy().flatten()
    t_np      = t_all.cpu().numpy().flatten()
    err_abs   = np.mean(np.abs(u_pred_np - u_real_np))
    err_rel   = (np.linalg.norm(u_pred_np - u_real_np, 2)
                / np.linalg.norm(u_real_np, 2))
    log(f'全域 L2 相对误差: {err_rel:.4e}  绝对误差: {err_abs:.4e}')

    save_dict = {
        # 全域曲线
        't_all':      t_np.reshape(-1, 1),
        'u_pred_all': u_pred_np.reshape(-1, 1),
        'u_real_all': u_real_np.reshape(-1, 1),
        'L2_error':   float(err_rel),
        'abs_error':  float(err_abs),
        # 元信息
        'T_BOUNDS':   np.array(T_BOUNDS),
        'N_SD':       N_SD,
    }

    with torch.no_grad():
        for q in range(N_SD):
            t_lo, t_hi = T_BOUNDS[q], T_BOUNDS[q + 1]
            t_sub  = torch.linspace(t_lo, t_hi, N_sub,
                                    device=device).unsqueeze(1)
            u_sub  = models[q](t_sub).cpu().numpy().flatten()
            u_ref  = analytical(t_sub).cpu().numpy().flatten()
            t_sub_np = t_sub.cpu().numpy().flatten()

            e_sub_rel = (np.linalg.norm(u_sub - u_ref, 2)
                        / np.linalg.norm(u_ref, 2))
            log(f'  子域{q+1:2d} [t={t_lo:.0f},{t_hi:.0f}] '
                f'L2相对误差: {e_sub_rel:.4e}')

            save_dict[f't_sub{q+1}']      = t_sub_np.reshape(-1, 1)
            save_dict[f'u_pred_sub{q+1}'] = u_sub.reshape(-1, 1)
            save_dict[f'u_real_sub{q+1}'] = u_ref.reshape(-1, 1)
            save_dict[f'L2_sub{q+1}']     = float(e_sub_rel)

    with torch.no_grad():
        for k in range(N_SD - 1):
            t_if_val = T_BOUNDS[k + 1]
            t_if     = torch.tensor([[t_if_val]], device=device)
            u_left   = models[k](t_if).item()
            u_right  = models[k + 1](t_if).item()
            u_exact  = analytical(t_if).item()
            jump     = abs(u_left - u_right)
            log(f'  界面{k+1:2d} t={t_if_val:.0f} | '
                f'u_left={u_left:.6f}  u_right={u_right:.6f}  '
                f'exact={u_exact:.6f}  jump={jump:.2e}')
            save_dict[f'if{k+1}_t']       = t_if_val
            save_dict[f'if{k+1}_u_left']  = u_left
            save_dict[f'if{k+1}_u_right'] = u_right
            save_dict[f'if{k+1}_u_exact'] = u_exact
            save_dict[f'if{k+1}_jump']    = jump

    for key in history:
        for q in range(N_SD):
            save_dict[f'loss_{key}_sub{q+1}'] = np.array(history[key][q])

    scipy.io.savemat(
        os.path.join(verify_dir, 'xpinn_ode_plot_data.mat'),
        save_dict)
    log('所有绘图数据已保存至 verify_data/xpinn_ode_plot_data.mat')

    for m in models:
        m.train()


# 主训练函数
def train():
    for d in ['logs', 'images', 'verify_data', 'model']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    models = [SubNet().to(device) for q in range(N_SD)]

    adam_opts = [torch.optim.Adam(models[q].parameters(), lr=LR)
                for q in range(N_SD)]
    lbfgs_opts = [
        torch.optim.LBFGS(models[q].parameters(), lr=1.0,
                        max_iter=100, history_size=100,
                        line_search_fn='strong_wolfe')
        for q in range(N_SD)
    ]

    data       = [sample_subdomain(q) for q in range(N_SD)]
    interfaces = [sample_interface(q) for q in range(N_SD - 1)]

    history = {key: [[] for _ in range(N_SD)]
            for key in ['total', 'pde', 'ic', 'uavg', 'res']}

    log('===== Adam 训练阶段 =====')
    for epoch in range(ADAM_EPOCHS):
        for q in range(N_SD):
            adam_opts[q].zero_grad()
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
                    f'Uavg: {history["uavg"][q][-1]:.3e} | '
                    f'Res: {history["res"][q][-1]:.3e}')

    log('\n===== LBFGS 训练阶段 =====')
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
                os.path.join(model_dir, f'xpinn_ode_subnet_{q}.pth'))
    log('\n所有子网络已保存。')
    save_plot_data(models, history)

if __name__ == '__main__':
    start = time.time()
    train()
    elapsed = (time.time() - start) / 3600
    log(f'\n===== 训练完成 =====\n总训练时间: {elapsed:.2f} 小时')