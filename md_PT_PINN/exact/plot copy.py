import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import matplotlib.ticker as ticker

WINDOWS_TO_PLOT = [6]   # 只绘制窗口6
# WINDOWS_TO_PLOT = None   # 默认绘制所有窗口，可按需改为列表


def plot_exact(t, x, real_u, save_path, vmin=None, vmax=None, window_id=None):
    """单独绘制 Exact 热力图"""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    if vmin is None or vmax is None:
        im = ax.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow')
        vmin_data, vmax_data = real_u.min(), real_u.max()
    else:
        im = ax.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
        vmin_data, vmax_data = vmin, vmax
    
    ax.set_xlabel('$t$', fontsize=14)
    ax.set_ylabel('$x$', fontsize=14)
    ax.set_title('Exact', fontsize=16)
    ax.tick_params(labelsize=12)
    ax.set_yticks([0, 3, 6])
    _set_xticks(ax, t, window_id)
    _add_colorbar(fig, ax, im, vmin_data, vmax_data)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pinn(t, x, u_pred, save_path, vmin=None, vmax=None, window_id=None):
    """单独绘制 PINN 热力图"""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    if vmin is None or vmax is None:
        im = ax.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow')
        vmin_data, vmax_data = u_pred.min(), u_pred.max()
    else:
        im = ax.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
        vmin_data, vmax_data = vmin, vmax
    
    ax.set_xlabel('$t$', fontsize=14)
    ax.set_ylabel('$x$', fontsize=14)
    ax.set_title('PINN', fontsize=16)
    ax.tick_params(labelsize=12)
    ax.set_yticks([0, 3, 6])
    _set_xticks(ax, t, window_id)
    _add_colorbar(fig, ax, im, vmin_data, vmax_data)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_loss(loss_dict, save_path):
    """单独绘制损失曲线"""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    ax.semilogy(loss_dict['total'], label='Total', linewidth=2)
    ax.semilogy(loss_dict['pde'],   label='PDE',   linewidth=1.5)
    ax.semilogy(loss_dict['ic'],    label='IC',    linewidth=1.5)
    ax.semilogy(loss_dict['bc'],    label='BC',    linewidth=1.5)
    if loss_dict.get('data') is not None and len(loss_dict['data']) > 0:
        ax.semilogy(loss_dict['data'], label='Data', linewidth=1.5)
    if loss_dict.get('fp') is not None and len(loss_dict['fp']) > 0:
        ax.semilogy(loss_dict['fp'],   label='FP',   linewidth=1.5)
    
    ax.legend(loc='upper right', fontsize=9, frameon=False)
    ax.set_xlabel('Iteration', fontsize=14)
    ax.set_ylabel('Loss', fontsize=14)
    ax.set_title('Training Loss with Adam and L-BFGS', fontsize=16)
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
    ax.axvline(x=20000, linestyle='--', color='gray', alpha=0.7, linewidth=1.5)
    ax.tick_params(labelsize=12)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(5000))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def _set_xticks(ax, t, window_id):
    if window_id is not None:
        t_min, t_max = t.min(), t.max()
        step = 5 if window_id == 1 else 10
        ticks = np.arange(t_min, t_max + step / 2, step)
        ticks = ticks[(ticks >= t_min) & (ticks <= t_max)]
        ax.set_xticks(ticks)


def _add_colorbar(fig, ax, im, vmin_data, vmax_data):
    if np.abs(vmax_data) < 1e-10:
        ticks_cb = np.linspace(vmin_data, vmax_data, 4)
        cb = fig.colorbar(im, ax=ax, shrink=0.8, aspect=20, pad=0.15)
        cb.set_ticks(ticks_cb)
        cb.ax.tick_params(labelsize=10)
    else:
        magnitude = int(np.floor(np.log10(np.abs(vmax_data))))
        scale_factor = 10 ** magnitude
        ticks_cb = np.linspace(vmin_data, vmax_data, 4)
        tick_labels = [f'{tick/scale_factor:.1f}' for tick in ticks_cb]
        cb = fig.colorbar(im, ax=ax, shrink=0.8, aspect=20, ticks=ticks_cb, pad=0.15)
        cb.ax.set_yticklabels(tick_labels)
        cb.ax.tick_params(labelsize=10)
        if magnitude != 0:
            cb.ax.text(0.5, 1.08, f'×10$^{{{magnitude}}}$',
                    transform=cb.ax.transAxes, ha='center', va='bottom', fontsize=10)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    verify_dir = os.path.join(script_dir, "verify_data")
    output_dir = os.path.join(script_dir, "results")
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.isdir(verify_dir):
        print(f"警告：verify_data 目录不存在")
        return

    verify_files = glob.glob(os.path.join(verify_dir, "verify_data_window_*.mat"))
    verify_files.sort(key=lambda f: int(f.split('_')[-1].split('.')[0]))

    for vfile in verify_files:
        win_id = int(vfile.split('_')[-1].split('.')[0])
        if WINDOWS_TO_PLOT is not None and win_id not in WINDOWS_TO_PLOT:
            continue
        print(f"处理窗口 {win_id}")

        # 加载热力图数据
        data = sio.loadmat(vfile)
        x, t = data['x'], data['t']
        real_u, u_pred = data['real_u'], data['uxt']
        vmin_global = min(real_u.min(), u_pred.min())
        vmax_global = max(real_u.max(), u_pred.max())

        # 加载损失曲线数据
        lfile = os.path.join(verify_dir, f"loss_window_{win_id}.mat")
        mat_data = sio.loadmat(lfile)
        loss_dict = {
            'total': mat_data['total'].flatten(),
            'pde':   mat_data['pde'].flatten(),
            'ic':    mat_data['ic'].flatten(),
            'bc':    mat_data['bc'].flatten(),
            'data':  mat_data['data'].flatten() if 'data' in mat_data and mat_data['data'].size > 0 else None,
            'fp':    mat_data['fp'].flatten()   if 'fp'   in mat_data and mat_data['fp'].size > 0   else None,
        }

        # 分别保存三张图
        plot_exact(t, x, real_u,
                   os.path.join(output_dir, f"exact_window_{win_id}.pdf"),
                   vmin=vmin_global, vmax=vmax_global, window_id=win_id)

        plot_pinn(t, x, u_pred,
                  os.path.join(output_dir, f"pinn_window_{win_id}.pdf"),
                  vmin=vmin_global, vmax=vmax_global, window_id=win_id)

        plot_loss(loss_dict,
                  os.path.join(output_dir, f"loss_window_{win_id}.pdf"))

    print(f"所有图像已保存至: {output_dir}")


if __name__ == "__main__":
    main()