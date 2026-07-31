import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import matplotlib.ticker as ticker

WINDOWS_TO_PLOT = [6]   # 只绘制窗口9,10
# WINDOWS_TO_PLOT = None   # 默认绘制所有窗口，可按需改为列表

def plot_combined(t, x, real_u, u_pred, loss_dict, save_path, vmin=None, vmax=None, window_id=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    # -------- (1) Exact --------
    ax1 = axes[0]
    if vmin is None or vmax is None:
        im1 = ax1.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow')
        vmin_data, vmax_data = real_u.min(), real_u.max()
    else:
        im1 = ax1.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
        vmin_data, vmax_data = vmin, vmax
    ax1.set_xlabel('$t$', fontsize=14)
    ax1.set_ylabel('$x$', fontsize=14)
    ax1.set_title('Exact', fontsize=16)
    ax1.tick_params(labelsize=12)
    # 强制纵轴刻度为 0, 3, 6
    ax1.set_yticks([0, 3, 6])
    _set_xticks(ax1, t, window_id)
    _add_colorbar(fig, ax1, im1, vmin_data, vmax_data)

    # -------- (2) PINN --------
    ax2 = axes[1]
    if vmin is None or vmax is None:
        im2 = ax2.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow')
    else:
        im2 = ax2.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow', vmin=vmin, vmax=vmax)
    ax2.set_xlabel('$t$', fontsize=14)
    ax2.set_ylabel('$x$', fontsize=14)
    ax2.set_title('PINN', fontsize=16)
    ax2.tick_params(labelsize=12)
    # 强制纵轴刻度为 0, 3, 6
    ax2.set_yticks([0, 3, 6])
    _set_xticks(ax2, t, window_id)
    _add_colorbar(fig, ax2, im2, vmin_data, vmax_data)

    # -------- (3) Loss Curve --------
    ax3 = axes[2]
    ax3.semilogy(loss_dict['total'], label='Total', linewidth=2)
    ax3.semilogy(loss_dict['pde'],   label='PDE',   linewidth=1.5)
    ax3.semilogy(loss_dict['ic'],    label='IC',    linewidth=1.5)
    ax3.semilogy(loss_dict['bc'],    label='BC',    linewidth=1.5)
    if loss_dict.get('data') is not None and len(loss_dict['data']) > 0:
        ax3.semilogy(loss_dict['data'], label='Data', linewidth=1.5)
    if loss_dict.get('fp') is not None and len(loss_dict['fp']) > 0:
        ax3.semilogy(loss_dict['fp'],   label='FP',   linewidth=1.5)
    ax3.legend(loc='upper right', fontsize=9, frameon=False)
    ax3.set_xlabel('Iteration', fontsize=14)
    ax3.set_ylabel('Loss', fontsize=14)
    ax3.set_title('Training Loss with Adam and L-BFGS', fontsize=16)
    ax3.set_yticks([1e-6, 1e-4, 1e-2, 1e0]) 
    ax3.axvline(x=20000, linestyle='--', color='gray', alpha=0.7, linewidth=1.5)
    ax3.tick_params(labelsize=12)
    ax3.xaxis.set_major_locator(ticker.MultipleLocator(5000))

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
        # 只在缩放因子不为 1（即 magnitude != 0）时显示 ×10^magnitude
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

        save_path = os.path.join(output_dir, f"combined_window_{win_id}.pdf")
        plot_combined(t, x, real_u, u_pred, loss_dict, save_path,
                    vmin=vmin_global, vmax=vmax_global, window_id=win_id)

    print(f"所有图像已保存至: {output_dir}")

if __name__ == "__main__":
    main()