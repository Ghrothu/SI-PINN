import matplotlib.pyplot as plt
import numpy as np
import os

py_path = os.path.dirname(os.path.abspath(__file__))

# 数据
T = [1, 10, 20, 30, 40, 50]
rel_error = [0.1073,1.1973,108.0612,144.6830,164.5242,110.1894]

# 创建图形
fig, ax = plt.subplots(figsize=(6, 4))

# 绘制相对误差（红色方块实线）
ax.plot(T, rel_error, 'r-s', linewidth=2, markersize=5, label='RE')

# 坐标轴设置
ax.set_xlabel(r'$T$', fontsize=17)
ax.set_ylabel('RE', fontsize=17)
ax.set_yscale('log')
ax.tick_params(labelsize=16) 
ax.set_xlim(0, 55)
ax.set_xticks([0, 20, 40])
# ----- 修改 y 轴范围与刻度 -----
ax.set_ylim(0.05, 300)                # 覆盖数据从 0.1 到 164
ax.set_yticks([ 1, 10, 100])      # 主要刻度
ax.set_yticklabels([ '0.01', '0.1', '1.0'])
ax.set_yticklabels([ '$10^{-2}$', '$10^{-1}$', '$10^{0}$'])

# # 图例
ax.legend(loc='upper left', fontsize=12, handlelength=3.5,frameon=False)

plt.tight_layout()
plt.savefig(os.path.join(py_path, 'RE_only.pdf'), dpi=600)
plt.savefig(os.path.join(py_path, 'RE_only.png'), dpi=600)
plt.show()