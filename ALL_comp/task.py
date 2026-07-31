import os
import torch
import torch.nn as nn
import numpy as np
import time
import pandas as pd
from datetime import datetime
import warnings
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
warnings.filterwarnings("ignore")
# 设置设备与随机种子
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42)
np.random.seed(42)

# 物理参数
beta = 1.0
x_min, x_max = 0.0, 2.0 * np.pi

# 数值超参数
N_IC = 1000        # 初始条件采样点数
N_BC = 1000        # 边界条件采样点数
N_PDE = 1000       # 域内残差点数
ADAM_EPOCHS = 20000
LBFGS_EPOCHS = 5000
ADAM_LR = 1e-3

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 60),
            nn.Tanh(),
            *[nn.Sequential(nn.Linear(60, 60), nn.Tanh()) for _ in range(7)],
            nn.Linear(60, 1)
        )
    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)

def pde_loss(model, x_pde, t_pde):
    """PDE 残差: u_t + u_x = 0"""
    u = model(x_pde, t_pde)
    u_x = torch.autograd.grad(u.sum(), x_pde, create_graph=True)[0]
    u_t = torch.autograd.grad(u.sum(), t_pde, create_graph=True)[0]
    residual = u_t + beta * u_x
    return torch.mean(residual**2)

def ic_loss(model, x_ic, t_ic, u_ic):
    """初始条件损失"""
    return torch.mean((model(x_ic, t_ic) - u_ic)**2)

def bc_loss(model, x_bc0, t_bc, x_bcL):
    """周期边界条件: u(0,t) = u(2π,t)"""
    return torch.mean((model(x_bc0, t_bc) - model(x_bcL, t_bc))**2)

def compute_l2_error(model, beta, T_val, n_points=200):
    """计算相对 L2 误差"""
    model.eval()
    x = torch.linspace(x_min, x_max, n_points, device=device)
    t = torch.linspace(0, T_val, n_points, device=device)
    X, T_grid = torch.meshgrid(x, t, indexing='ij')
    X_flat = X.reshape(-1, 1)
    T_flat = T_grid.reshape(-1, 1)
    with torch.no_grad():
        u_pred = model(X_flat, T_flat).cpu().numpy().flatten()
    u_exact = torch.sin(X_flat - beta * T_flat).cpu().numpy().flatten()
    l2_error = np.linalg.norm(u_pred - u_exact) / np.linalg.norm(u_exact)
    model.train()
    return l2_error

def train_for_T(T_val):
    """对给定的 T 进行训练，返回 (相对L2误差, 训练总秒数)"""
    print(f"\n{'='*60}")
    print(f"开始训练: T = {T_val}")
    print(f"{'='*60}")

    model = PINN().to(device)
    
    # 采样训练点（注意 t 的范围随 T_val 变化）
    x_ic = torch.rand(N_IC, 1, device=device) * (x_max - x_min) + x_min
    t_ic = torch.zeros(N_IC, 1, device=device)
    u_ic = torch.sin(x_ic)
    
    t_bc = torch.rand(N_BC, 1, device=device) * T_val
    x_bc0 = torch.zeros(N_BC, 1, device=device)
    x_bcL = torch.full((N_BC, 1), x_max, device=device)
    
    x_pde = torch.rand(N_PDE, 1, device=device) * (x_max - x_min) + x_min
    t_pde = torch.rand(N_PDE, 1, device=device) * T_val
    x_pde.requires_grad_(True)
    t_pde.requires_grad_(True)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
    lbfgs_opt = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=100,
                                history_size=100, line_search_fn='strong_wolfe')
    
    start_time = time.time()
    
    # Adam 阶段
    print("Adam 阶段...")
    for epoch in range(ADAM_EPOCHS):
        optimizer.zero_grad()
        loss_pde = pde_loss(model, x_pde, t_pde)
        loss_ic = ic_loss(model, x_ic, t_ic, u_ic)
        loss_bc = bc_loss(model, x_bc0, t_bc, x_bcL)
        loss = loss_pde + loss_ic + loss_bc
        loss.backward()
        optimizer.step()
        
        if (epoch+1) % 2000 == 0:
            print(f"  Adam epoch {epoch+1:5d} | loss: {loss.item():.4e}")
    
    # LBFGS 阶段
    print("LBFGS 阶段...")
    def closure():
        lbfgs_opt.zero_grad()
        x_pde.requires_grad_(True)
        t_pde.requires_grad_(True)
        l_pde = pde_loss(model, x_pde, t_pde)
        l_ic = ic_loss(model, x_ic, t_ic, u_ic)
        l_bc = bc_loss(model, x_bc0, t_bc, x_bcL)
        l_total = l_pde + l_ic + l_bc
        l_total.backward()
        return l_total
    
    for epoch in range(LBFGS_EPOCHS):
        lbfgs_opt.step(closure)
        if (epoch+1) % 1000 == 0:
            x_pde.requires_grad_(True)
            t_pde.requires_grad_(True)
            l_pde = pde_loss(model, x_pde, t_pde)
            with torch.no_grad():
                l_ic = ic_loss(model, x_ic, t_ic, u_ic)
                l_bc = bc_loss(model, x_bc0, t_bc, x_bcL)
            loss_total = (l_pde + l_ic + l_bc).item()
            print(f"  LBFGS epoch {epoch+1:5d} | loss: {loss_total:.4e}")
    
    training_time = time.time() - start_time
    l2_error = compute_l2_error(model, beta, T_val)
    print(f"训练完成 | T={T_val} | L2误差 = {l2_error:.4e} | 耗时 = {training_time:.2f} 秒")
    
    return l2_error, training_time

def main():
    T_list = [1, 10, 20, 30, 40, 50]
    results = []
    for T_val in T_list:
        error, t_train = train_for_T(T_val)
        results.append({
            'T': T_val,
            'Relative_L2_Error': error,
            'Training_Time_sec': t_train
        })
    
    df = pd.DataFrame(results)
    print("\n" + "="*60)
    print("最终结果汇总")
    print("="*60)
    print(df.to_string(index=False))
    
    # 保存结果到 results 文件夹
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    filename = f"pinn_advection_noNorm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    save_path = os.path.join(results_dir, filename)
    df.to_csv(save_path, index=False)
    print(f"\n结果已保存至: {save_path}")
    
if __name__ == "__main__":
    main()