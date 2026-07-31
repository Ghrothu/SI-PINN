import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import matplotlib.ticker as ticker

WINDOWS_TO_PLOT = [6]   # 只绘制窗口6
# WINDOWS_TO_PLOT = None   # 默认绘制所有窗口，可按需改为列表


def plot_exact(ax, t, x, real_u, vmin=None, vmax=None, window_id=None):
    """在指定 ax 上绘制 Exact 热力图，返回 im 及颜色范围"""
    if vmin is None or vmax is None:
        im = ax.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow', rasterized=True)
        vmin_data, vmax_data = real_u.min(), real_u.max()
    else:
        im = ax.pcolormesh(t, x, real_u, shading='auto', cmap='rainbow',
                           vmin=vmin, vmax=vmax, rasterized=True)
        vmin_data, vmax_data = vmin, vmax

    ax.set_xlabel('$t$', fontsize=22)
    ax.set_ylabel('$x$', fontsize=22)
    ax.set_title('Exact', fontsize=22)
    ax.tick_params(labelsize=22)
    ax.set_yticks([0, 3, 6])
    _set_xticks(ax, t, window_id)
    return im, vmin_data, vmax_data


def plot_pinn(ax, t, x, u_pred, vmin=None, vmax=None, window_id=None):
    """在指定 ax 上绘制 PINN 热力图，返回 im 及颜色范围"""
    if vmin is None or vmax is None:
        im = ax.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow', rasterized=True)
        vmin_data, vmax_data = u_pred.min(), u_pred.max()
    else:
        im = ax.pcolormesh(t, x, u_pred, shading='auto', cmap='rainbow',
                           vmin=vmin, vmax=vmax, rasterized=True)
        vmin_data, vmax_data = vmin, vmax

    ax.set_xlabel('$t$', fontsize=22)
    ax.set_ylabel('$x$', fontsize=22)
    ax.set_title('PINN', fontsize=22)
    ax.tick_params(labelsize=22)
    ax.set_yticks([0, 3, 6])
    _set_xticks(ax, t, window_id)
    return im, vmin_data, vmax_data


def plot_loss(ax, loss_dict):
    """在指定 ax 上绘制损失曲线"""
    ax.semilogy(loss_dict['total'], label='Total', linewidth=2)
    ax.semilogy(loss_dict['pde'],   label='PDE',   linewidth=1.5)
    ax.semilogy(loss_dict['ic'],    label='IC',    linewidth=1.5)
    ax.semilogy(loss_dict['bc'],    label='BC',    linewidth=1.5)
    if loss_dict.get('data') is not None and len(loss_dict['data']) > 0:
        ax.semilogy(loss_dict['data'], label='Data', linewidth=1.5)
    if loss_dict.get('fp') is not None and len(loss_dict['fp']) > 0:
        ax.semilogy(loss_dict['fp'],   label='FP',   linewidth=1.5)

    ax.legend(loc='upper right', fontsize=20, frameon=False)
    ax.set_xlabel('Iteration', fontsize=22)
    ax.set_ylabel('Loss', fontsize=22)
    ax.set_title('Training Loss with Adam and L-BFGS', fontsize=22)
    ax.set_yticks([1e-4, 1e-2, 1e0])
    ax.axvline(x=20000, linestyle='--', color='gray', alpha=0.7, linewidth=1.5)
    ax.tick_params(labelsize=22)
    ax.set_xticks([0, 10000, 20000])

def _set_xticks(ax, t, window_id):
    if window_id is not None:
        t_min, t_max = t.min(), t.max()
        step = 5 if window_id == 1 else 10
        ticks = np.arange(t_min, t_max + step / 2, step)
        ticks = ticks[(ticks >= t_min) & (ticks <= t_max)]
        ax.set_xticks(ticks)

def _add_colorbar(fig, ax, im, vmin_data, vmax_data):
    """为指定的 ax 添加 colorbar，固定刻度为 -1, 0, 1"""
    cb = fig.colorbar(im, ax=ax, shrink=0.8, aspect=20, pad=0.05)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(['-1', '0', '1'])
    cb.ax.tick_params(labelsize=20)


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

        # 创建不等宽子图：前两个较窄，第三个更宽（比例为1:1:1.8）
        fig, axes = plt.subplots(1, 3, figsize=(24, 5), 
                                 gridspec_kw={'width_ratios': [1, 1, 1.8]})
        # 调整子图间水平间距（由于第三个变宽，可适当减小）
        plt.subplots_adjust(wspace=0.2)

        # 绘制 Exact
        im_exact, vmin_e, vmax_e = plot_exact(axes[0], t, x, real_u,
                                              vmin=vmin_global, vmax=vmax_global,
                                              window_id=win_id)
        _add_colorbar(fig, axes[0], im_exact, vmin_e, vmax_e)

        # 绘制 PINN
        im_pinn, vmin_p, vmax_p = plot_pinn(axes[1], t, x, u_pred,
                                            vmin=vmin_global, vmax=vmax_global,
                                            window_id=win_id)
        _add_colorbar(fig, axes[1], im_pinn, vmin_p, vmax_p)

        # 绘制 Loss
        plot_loss(axes[2], loss_dict)

        # 保存组合图
        save_path = os.path.join(output_dir, f"combined_window_{win_id}.png")
        fig.savefig(save_path, dpi=600, bbox_inches='tight')
        plt.close(fig)

    print(f"所有组合图像已保存至: {output_dir}")


if __name__ == "__main__":
    main()