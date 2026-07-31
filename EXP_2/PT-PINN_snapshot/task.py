import os, time, warnings
import numpy as np
import torch
import torch.nn as nn
import scipy.io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")

py_path = os.path.dirname(os.path.abspath(__file__))

#  日志
log_dir  = os.path.join(py_path, 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'train_log.txt')
with open(log_file, 'w', encoding='utf-8') as f:
    f.write('PT-PINN 训练日志开始\n')

def log(msg):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

#  随机种子 & 设备
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log(f'Using device: {device}')

#  问题参数
T_END = 100.0   # 总时间终点

# PT-PINN 预训练区间上界序列 (0, T1], (0, T2], ..., (0, T_k]
PT_INTERVALS = [10, 20, 30, 40, 50, 60, 70, 80, 90]   # k=9 个预训练步
#  采样规模
N_IC  = 1000    # 初始条件点
N_PDE = 2000    # PDE残差配点
N_SP  = 1000    # 伪标签监督点

#  训练轮次
ADAM_EPOCHS  = 20000
LBFGS_EPOCHS = 5000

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
def analytical(t: torch.Tensor) -> torch.Tensor:
    """u(t) = 0.1*t + sin(t)"""
    return 0.1 * t + torch.sin(t)


# ═══════════════════════════════════════════════════════════════
#  激活值快照记录（仅在正式训练步启用）
# ═══════════════════════════════════════════════════════════════
N_PROBE = 100   # 探针点数

def record_snapshot(model: PINN, t_probe: torch.Tensor) -> np.ndarray:
    """
    记录 8 个隐藏层 tanh 输出。
    该网络用具名层写成（layer1~layer8 为隐藏层），逐层显式调用。
    返回形状 (N_probe, 8, 60)
    """
    with torch.no_grad():
        activations = []
        x_cur = t_probe
        for layer in [model.layer1, model.layer2, model.layer3, model.layer4,
                      model.layer5, model.layer6, model.layer7, model.layer8]:
            x_cur = torch.tanh(layer(x_cur))
            activations.append(x_cur.cpu().numpy())  # (N_probe, 60)
        act_array = np.stack(activations, axis=1)     # (N_probe, 8, 60)
    return act_array


# ═══════════════════════════════════════════════════════════════
#  损失函数
# ═══════════════════════════════════════════════════════════════
def loss_pde(model: PINN, t: torch.Tensor) -> torch.Tensor:
    """
    ODE 残差: u'(t) - 0.1 - cos(t) = 0
    t 须已 requires_grad=True
    """
    u   = model(t)
    u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    return torch.mean((u_t - 0.1 - torch.cos(t)) ** 2)


def loss_ic(model: PINN, t0: torch.Tensor) -> torch.Tensor:
    """初始条件: u(0) = 0"""
    return torch.mean(model(t0) ** 2)


def loss_sp(model: PINN,
            t_sp: torch.Tensor,
            u_sp: torch.Tensor) -> torch.Tensor:
    """
    额外监督损失（论文公式 3.3）
    L_sp = mean( |u_θ(t_i) - u_θp(t_i)|^2 )
    """
    return torch.mean((model(t_sp) - u_sp) ** 2)


# ═══════════════════════════════════════════════════════════════
#  数据采样
# ═══════════════════════════════════════════════════════════════
def sample_pde(T_upper: float) -> torch.Tensor:
    """在 (0, T_upper] 随机采样 N_PDE 个残差点"""
    t = (T_upper * torch.rand(N_PDE, 1, device=device)).requires_grad_(True)
    return t


def sample_ic() -> torch.Tensor:
    """初始条件点 t=0"""
    return torch.zeros(N_IC, 1, device=device)


def generate_sp_data(prev_model: PINN,
                     T_sp: float):
    """
    用上一步训练好的模型在 [0, T_sp] 内生成伪标签
    对应论文公式 (3.4): τ_sp = {(t_i, u_θp(t_i))}
    """
    prev_model.eval()
    t_sp = (T_sp * torch.rand(N_SP, 1, device=device))
    with torch.no_grad():
        u_sp = prev_model(t_sp)
    prev_model.train()
    return t_sp, u_sp


# ═══════════════════════════════════════════════════════════════
#  L-BFGS 闭包
# ═══════════════════════════════════════════════════════════════
def make_closure(model, optimizer,
                 t_pde, t_ic,
                 t_sp=None, u_sp=None):
    def closure():
        optimizer.zero_grad()
        t_pde.requires_grad_(True)
        l = loss_pde(model, t_pde) + loss_ic(model, t_ic)
        if t_sp is not None:
            l = l + loss_sp(model, t_sp, u_sp)
        l.backward()
        return l
    return closure


# ═══════════════════════════════════════════════════════════════
#  单步训练（对应 Algorithm 2 中每个预训练步 / 正式训练步）
# ═══════════════════════════════════════════════════════════════
def train_one_step(model: PINN,
                   T_upper: float,
                   step_name: str,
                   t_sp=None, u_sp=None,
                   adam_epochs: int = ADAM_EPOCHS,
                   lbfgs_epochs: int = LBFGS_EPOCHS,
                   record_snapshots: bool = False,
                   N_probe: int = N_PROBE):
    """
    在时间域 [0, T_upper] 上训练 model（含重采样）。
    t_sp, u_sp : 来自上一步的额外监督数据（论文公式 3.3/3.4）；
                 第 1 个预训练步传 None。
    record_snapshots : 是否记录激活值快照（仅正式训练步建议开启）。
    返回各损失历史列表，以及快照字典 snapshots（未开启时为 None）。
    """
    model.train()

    adam  = torch.optim.Adam(model.parameters(), lr=1e-3)
    lbfgs = torch.optim.LBFGS(
        model.parameters(), lr=1.0,
        max_iter=100, history_size=100,
        line_search_fn='strong_wolfe')

    # 固定数据
    t_ic  = sample_ic()
    t_pde = sample_pde(T_upper)    # 初始残差配点

    hist_total, hist_pde, hist_ic, hist_sp, hist_gn = [], [], [], [], []

    # 探针网格（仅在开启快照记录时构造）
    if record_snapshots:
        t_probe = torch.linspace(0, T_upper, N_probe, device=device).unsqueeze(1)
        snapshot_activations = []
        snapshot_labels = []

    log(f"\n{'='*62}")
    log(f"  {step_name}   时间域 [0, {T_upper}]")
    log(f"{'='*62}")

    # ── Adam 阶段（含残差重采样）──────────────────────────────────────────
    for epoch in range(adam_epochs):

        if record_snapshots and epoch % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, t_probe))
            snapshot_labels.append(f"Adam_{epoch}")

        adam.zero_grad()

        l_pde_ = loss_pde(model, t_pde)
        l_ic_  = loss_ic(model, t_ic)
        total  = l_pde_ + l_ic_

        l_sp_ = torch.tensor(0.0, device=device)
        if t_sp is not None:
            l_sp_ = loss_sp(model, t_sp, u_sp)
            total = total + l_sp_

        total.backward()
        gn = sum(p.grad.data.norm(2).item()
                 for p in model.parameters() if p.grad is not None)
        adam.step()

        hist_total.append(total.item())
        hist_pde.append(l_pde_.item())
        hist_ic.append(l_ic_.item())
        hist_sp.append(l_sp_.item())
        hist_gn.append(gn)

        if epoch % 1000 == 0:
            sp_str = f' | SP: {l_sp_.item():.4e}' if t_sp is not None else ''
            log(f'  [Adam] {step_name} Epoch {epoch:5d} | '
                f'Total: {total.item():.4e} | '
                f'PDE: {l_pde_.item():.4e} | '
                f'IC: {l_ic_.item():.4e}{sp_str} | '
                f'GradNorm: {gn:.4e}')

    # Adam 阶段结束后补记一次快照（对应训练完成时刻）
    if record_snapshots:
        snapshot_activations.append(record_snapshot(model, t_probe))
        snapshot_labels.append(f"Adam_{adam_epochs}")

    # ── L-BFGS 阶段 ───────────────────────────────────────────────────────
    closure_fn = make_closure(model, lbfgs, t_pde, t_ic, t_sp, u_sp)

    for epoch in range(lbfgs_epochs):
        lbfgs.step(closure_fn)

        if record_snapshots and (epoch + 1) % 1000 == 0:
            snapshot_activations.append(record_snapshot(model, t_probe))
            snapshot_labels.append(f"LBFGS_{epoch + 1}")

        # 重新计算损失（仅用于记录）
        l_pde_ = loss_pde(model, t_pde)
        with torch.no_grad():
            l_ic_  = loss_ic(model, t_ic)
            l_sp_  = (loss_sp(model, t_sp, u_sp)
                      if t_sp is not None
                      else torch.tensor(0.0, device=device))
        total = l_pde_ + l_ic_ + l_sp_

        gn = sum(p.grad.data.norm(2).item()
                 for p in model.parameters() if p.grad is not None)

        hist_total.append(total.item())
        hist_pde.append(l_pde_.item())
        hist_ic.append(l_ic_.item())
        hist_sp.append(l_sp_.item())
        hist_gn.append(gn)

        if epoch % 500 == 0:
            sp_str = f' | SP: {l_sp_.item():.4e}' if t_sp is not None else ''
            log(f'  [LBFGS] {step_name} Epoch {epoch:5d} | '
                f'Total: {total.item():.4e} | '
                f'PDE: {l_pde_.item():.4e} | '
                f'IC: {l_ic_.item():.4e}{sp_str} | '
                f'GradNorm: {gn:.4e}')

    snapshots = None
    if record_snapshots:
        snapshots = {
            "activations": np.array(snapshot_activations),  # (n_snap, N_probe, 8, 60)
            "labels":      np.array(snapshot_labels),        # (n_snap,)
            "t_probe":     t_probe.detach().cpu().numpy().flatten(),  # (N_probe,)
        }

    return hist_total, hist_pde, hist_ic, hist_sp, hist_gn, snapshots


# ═══════════════════════════════════════════════════════════════
#  验证
# ═══════════════════════════════════════════════════════════════
def verify(model: PINN, T_upper: float, step_name: str):
    model.eval()
    t_val  = torch.linspace(0, T_upper, 2000, device=device).unsqueeze(1)
    with torch.no_grad():
        u_pred = model(t_val)
    u_real = analytical(t_val)

    u_pred_np = u_pred.cpu().numpy().flatten()
    u_real_np = u_real.cpu().numpy().flatten()
    L2  = np.linalg.norm(u_real_np - u_pred_np, 2) / np.linalg.norm(u_real_np, 2)
    MAE = np.mean(np.abs(u_real_np - u_pred_np))

    log(f'  >> [{step_name}] [0,{T_upper}]  '
        f'相对L2误差: {L2:.4e}  绝对误差: {MAE:.4e}')
    model.train()
    return L2, MAE


# ═══════════════════════════════════════════════════════════════
#  绘图工具
# ═══════════════════════════════════════════════════════════════
def plot_loss(hist_total, hist_pde, hist_ic, hist_sp,
              hist_gn, step_name, adam_epochs):
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # 损失曲线
    ax1.semilogy(hist_total, label='Total',  lw=1.5)
    ax1.semilogy(hist_pde,   label='PDE',    lw=1.2)
    ax1.semilogy(hist_ic,    label='IC',     lw=1.2)
    if any(v > 0 for v in hist_sp):
        ax1.semilogy(hist_sp, label='SP (伪标签)', lw=1.2, linestyle='--')
    ax1.axvline(x=adam_epochs, linestyle=':', color='gray', label='Adam→LBFGS')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss (log)')
    ax1.set_title(f'Loss — {step_name}')
    ax1.legend(fontsize=8)

    # 梯度范数
    ax2.semilogy(hist_gn, color='darkorange', lw=1.2)
    ax2.axvline(x=adam_epochs, linestyle=':', color='gray')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Grad Norm (log)')
    ax2.set_title(f'Gradient Norm — {step_name}')

    plt.tight_layout()
    safe_name = step_name.replace('[', '').replace(']', '').replace(',', '_').replace(' ', '')
    plt.savefig(os.path.join(img_dir, f'loss_{safe_name}.png'), dpi=120)
    plt.close()


def plot_final(model: PINN):
    """最终结果：精确解、预测解、误差三图并排"""
    model.eval()
    t_val  = torch.linspace(0, T_END, 5000, device=device).unsqueeze(1)
    with torch.no_grad():
        u_pred = model(t_val).cpu().numpy().flatten()
    u_real = analytical(t_val).cpu().numpy().flatten()
    t_np   = t_val.cpu().numpy().flatten()

    fig, axes = plt.subplots(1, 3, figsize=(10, 6))

    axes[0].plot(t_np, u_real,  'b-',  lw=1.5, label='Exact')
    axes[0].plot(t_np, u_pred,  'r--', lw=1.2, label='PT-PINN')
    axes[0].set_title('Solution'); axes[0].set_xlabel('t')
    axes[0].legend()

    axes[1].plot(t_np, np.abs(u_pred - u_real), 'g-', lw=1.2)
    axes[1].set_title('Absolute Error'); axes[1].set_xlabel('t')
    axes[1].set_ylabel('|u_pred - u_exact|')

    axes[2].plot(t_np, u_real,  'b-',  lw=1.5, label='Exact',   alpha=0.7)
    axes[2].plot(t_np, u_pred,  'r--', lw=1.2, label='PT-PINN', alpha=0.7)
    axes[2].set_xlim([T_END - 20, T_END])
    axes[2].set_title(f'Solution')
    axes[2].set_xlabel('t'); axes[2].legend()
    plt.tight_layout()
    img_dir = os.path.join(py_path, 'images')
    os.makedirs(img_dir, exist_ok=True)
    plt.savefig(os.path.join(img_dir, 'PT_PINN_final.png'), dpi=300)
    plt.savefig(os.path.join(img_dir, 'PT_PINN_final.pdf'))
    plt.close()
    log('最终结果图已保存')
    model.train()

def main():
    for d in ['data', 'model', 'images', 'logs', 'plot_loss_data', 'verify_data']:
        os.makedirs(os.path.join(py_path, d), exist_ok=True)

    start_time = time.time()

    log('PT-PINN 开始训练')


    T1    = PT_INTERVALS[0]
    model = PINN().to(device)

    step_name = f'Pre-train-1 [0,{T1}]'
    tl, pl, il, sl, gl, _ = train_one_step(
        model, T1, step_name,
        t_sp=None, u_sp=None)

    plot_loss(tl, pl, il, sl, gl, step_name, ADAM_EPOCHS)
    verify(model, T1, 'Pre-train-1')
    torch.save(model.state_dict(),
            os.path.join(py_path, 'model', f'model_pre1_0_{T1}.pth'))

    # 保存损失数据
    scipy.io.savemat(
        os.path.join(py_path, 'plot_loss_data', f'pre1_0_{T1}.mat'),
        {'total': np.array(tl), 'pde': np.array(pl),
        'ic': np.array(il), 'sp': np.array(sl), 'grad': np.array(gl)})

    for k_idx, T_k in enumerate(PT_INTERVALS[1:], start=2):
        T_prev = PT_INTERVALS[k_idx - 2]   # 上一步的时间上界

        t_sp, u_sp = generate_sp_data(model, T_prev)

        step_name = f'Pre-train-{k_idx} [0,{T_k}]'
        tl, pl, il, sl, gl, _ = train_one_step(
            model, T_k, step_name,
            t_sp=t_sp, u_sp=u_sp)

        plot_loss(tl, pl, il, sl, gl, step_name, ADAM_EPOCHS)
        verify(model, T_k, f'Pre-train-{k_idx}')
        torch.save(model.state_dict(),
                os.path.join(py_path, 'model',
                    f'model_pre{k_idx}_0_{T_k}.pth'))
        scipy.io.savemat(
            os.path.join(py_path, 'plot_loss_data',
                        f'pre{k_idx}_0_{T_k}.mat'),
            {'total': np.array(tl), 'pde': np.array(pl),
            'ic': np.array(il), 'sp': np.array(sl), 'grad': np.array(gl)})     

    # ──────────────────────────────────────────────────────────────
    #  正式训练步：[0, T_END]
    #  论文 Algorithm 2 "Formal training step"
    # ──────────────────────────────────────────────────────────────
    T_last      = PT_INTERVALS[-1]
    t_sp, u_sp  = generate_sp_data(model, T_last)   # 来自最后预训练步

    step_name = f'Formal [0,{int(T_END)}]'
    tl, pl, il, sl, gl, snapshots = train_one_step(
        model, T_END, step_name,
        t_sp=t_sp, u_sp=u_sp,
        record_snapshots=True)

    # 保存正式训练步的激活值快照
    snap_dir = os.path.join(py_path, 'results')
    os.makedirs(snap_dir, exist_ok=True)
    snap_path = os.path.join(snap_dir, 'snapshots.npz')
    np.savez(snap_path, **snapshots)
    log(f'快照已保存: results/snapshots.npz')

    plot_loss(tl, pl, il, sl, gl, step_name, ADAM_EPOCHS)
    L2_final, MAE_final = verify(model, T_END, 'Formal')

    torch.save(model.state_dict(),
            os.path.join(py_path, 'model', 'model_PT_PINN_final.pth'))   
    scipy.io.savemat(
        os.path.join(py_path, 'plot_loss_data', 'formal_0_100.mat'),
        {'total': np.array(tl), 'pde': np.array(pl),
        'ic': np.array(il), 'sp': np.array(sl), 'grad': np.array(gl)})

    # ──────────────────────────────────────────────────────────────
    #  最终绘图 & 数据保存
    # ──────────────────────────────────────────────────────────────
    plot_final(model)

    # 保存验证数据
    model.eval()
    t_save = torch.linspace(0, T_END, 5000, device=device).unsqueeze(1)
    with torch.no_grad():
        u_pred_save = model(t_save)
    u_real_save = analytical(t_save)
    scipy.io.savemat(
        os.path.join(py_path, 'verify_data', 'verify_PT_PINN.mat'),
        {'t':        t_save.cpu().numpy(),
        'u_pred':   u_pred_save.cpu().numpy(),
        'u_real':   u_real_save.cpu().numpy(),
        'L2_error': L2_final,
        'MAE':      MAE_final})

    elapsed = (time.time() - start_time) / 3600
    log(f'\n{"="*62}')
    log(f'PT-PINN 训练完成')
    log(f'最终相对L2误差: {L2_final:.4e}  |  平均绝对误差: {MAE_final:.4e}')
    log(f'总训练时间: {elapsed:.3f} 小时')
    log(f'{"="*62}')


if __name__ == '__main__':
    main()