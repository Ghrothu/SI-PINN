import matplotlib.pyplot as plt
import numpy as np
import os

# 当前脚本所在目录（用于保存图片）
py_path = os.path.dirname(os.path.abspath(__file__))

# 生成数据
x = np.linspace(-5, 5, 1000)
tanh_x = np.tanh(x)
deriv_tanh = 1 - tanh_x**2

# 绘图
plt.figure(figsize=(8, 6))

# 两条曲线：tanh(x) 和它的导数
plt.plot(x, tanh_x, 'r-', linewidth=2, label=r"tanh $(X)$")
plt.plot(x, deriv_tanh, 'k-', linewidth=2, label=r"$\dfrac{d}{dX}\,\mathrm{tanh}\ (X)$")
plt.legend(prop={'family': 'Times New Roman', 'size': 12})
# 坐标轴范围
plt.xlim(-5, 5)
plt.ylim(-1.2, 1.2)
plt.yticks([-1,0,1], ['-1','0','1']) 
plt.xlabel(r'$X$', fontsize=22)
plt.tick_params(axis='both', labelsize=20) 
# plt.ylabel(r'', fontsize=14)
plt.legend(loc='upper left', fontsize=20, handlelength=3.5, frameon=False)

# 紧凑布局并保存
plt.tight_layout()
plt.savefig(os.path.join(py_path, 'tanh_and_derivative.pdf'), dpi=600)
plt.savefig(os.path.join(py_path, 'tanh_and_derivative.png'), dpi=600)
# plt.show()