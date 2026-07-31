import matplotlib.pyplot as plt
import numpy as np
import os

# 获取当前文件路径
py_path = os.path.dirname(os.path.abspath(__file__))

# x 坐标（1 到 9）
x = [1, 2, 3, 4, 5, 6, 7, 8, 9]

# 四组数据（单位：%）
y_1d    = [0.0108, 0.0209, 0.0522, 0.0870, 0.0978, 0.0931, 0.0901, 0.0916, 0.100]      # 红色
y_ode   = [0.000236, 0.000228, 0.000158, 0.0000929, 0.0000593, 0.0000458, 0.000176, 0.000253, 0.000255]  # 黑色
y_kdv   = [0.00271, 0.00570, 0.00937, 0.0137, 0.0185, 0.0231, 0.0280, 0.0336, 0.0397]      # 绿色

plt.figure(figsize=(8, 5))

# 设置纵轴为对数刻度（关键修改）
plt.yscale('log')
import matplotlib.ticker as ticker
# 调整纵轴范围（手动设置下限为0.005，上限10，覆盖所有数据）
ax = plt.gca()
plt.ylim(0.0005, 100)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
ax.set_yticklabels(['$10^{-6}$', '$10^{-4}$', '$10^{-2}$', '$10^{0}$'])

# 四条曲线（线型和标记保持不变）
plt.plot(x, y_1d,  'r-s', linewidth=2, markersize=8, label='Convection')
plt.plot(x, y_ode, 'k-o', linewidth=2, markersize=8, label='ODE')
plt.plot(x, y_kdv, 'g-^', linewidth=2, markersize=8, label='KdV')

# 横坐标标签
plt.xticks(x, [f'$w_{i}$' for i in range(1, 10)], fontsize=12)
plt.xlabel(r'$w$', fontsize=14)
plt.ylabel('RE', fontsize=14)

# # 网格（同时显示主要和次要网格，便于对数轴读数）
# plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.6)

# 图例置于左上角
plt.legend(loc='upper left', fontsize=10, handlelength=3.5,frameon=False)

plt.tight_layout()
plt.savefig(os.path.join(py_path, 'RE_curve_all_log.pdf'), dpi=600)
plt.savefig(os.path.join(py_path, 'RE_curve_all_log.png'), dpi=600)
plt.show()