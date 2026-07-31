import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
import scipy.io as sio
import scipy
# import contextlib
from soap import SOAP
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
# plt.rcParams['font.sans-serif'] = ['SimHei']
warnings.filterwarnings("ignore")
py_path = os.path.dirname(os.path.abspath(__file__))
# 定义保存日志的文件路径
log_dir = py_path + '\logs'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_log.txt")
with open(log_file, "w", encoding="utf-8") as f:
    f.write("训练日志开始\n")
torch.manual_seed(42)
np.random.seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_train_initial = 2000
N_train_boundary = 2000
N_train_pde = 2000
N_train_constraint = 1000

# 训练参数设置
adam_epochs=[20000,20000,20000,20000,20000,
            20000,20000,20000,20000,20000,
            20000,20000,20000,20000,20000,
            20000,20000,20000]
lbfgs_epochs=[5000,5000,5000,5000,5000,
            5000,5000,5000,5000,5000,
            5000,5000,5000,5000,5000,
            5000,5000,5000]
# 参数设置
T = 100                 # 总时间
β = 1                   # 对流系数
dT = 10                 # 每个分段区间长度
N = int(T / dT)         # 分段区间数量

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

# PDE残差损失计算
def pde_loss(model: PINN, x_pde, t_pde):
    u_pde = model(x_pde, t_pde)
    # u_pde = torch.clamp(model(x_pde, t_pde), -10, 10)
    du_dx = torch.autograd.grad(u_pde.sum(),x_pde, create_graph=True)[0]
    du_dt = torch.autograd.grad(u_pde.sum(),t_pde, create_graph=True)[0]
    residual = du_dt + β * du_dx
    loss_pde = torch.mean((residual) ** 2)
    return loss_pde

# 初始条件损失计算
def init_loss(model: PINN, x_ic, t_ic, u_ic):
    u_ic_pred = model(x_ic, t_ic)
    residual = u_ic_pred - u_ic
    loss_init = torch.mean((residual) ** 2)
    return loss_init

# 边界条件损失计算
def bc_loss(model: PINN, x_bc0, t_bc0, x_bcL):
    u_bc0 = model(x_bc0, t_bc0)
    u_bcL = model(x_bcL, t_bc0)
    residual = u_bc0 - u_bcL
    loss_bc = torch.mean((residual) ** 2)
    return loss_bc

# 历史解约束损失计算
def prev_loss(model: PINN, x_prev, t_prev, u_prev):
    u_prev_pred = model(x_prev, t_prev)
    residual = u_prev_pred - u_prev
    loss_prev = torch.mean((residual) ** 2)
    return loss_prev

# 数据生成函数
def generate_data(i: int,big_windows_tag: bool):
    if i == 1:
        # 第二个窗口[0,20]
        # 窗口二的pde残差点
        x_train_pde = (2 * np.pi * torch.rand(N_train_pde, 1)).to(device)
        t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
        x_train_pde.requires_grad_()
        t_train_pde.requires_grad_()
        # 窗口二的初始条件数据点
        t_train_initial = torch.zeros((N_train_initial,1),device=device)
        x_train_initial = 2 * np.pi * torch.rand(N_train_initial, 1, device=device)
        u_train_initial = torch.sin(x_train_initial)
        # 窗口二的边界条件数据点
        t_train_boundary = (2 * dT * torch.rand(N_train_boundary, 1)).to(device)
        x_train_boundary_2pi = 2 * np.pi * torch.ones((N_train_boundary, 1)).to(device)
        x_train_boundary_0 = torch.zeros((N_train_boundary, 1)).to(device)
        # 范围约束点
        data_rand = scipy.io.loadmat(py_path + '\\data\\Minwindows_pre_data_t_(0,10).mat')
        t_train_constraint_data = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
        x_train_constraint_data = torch.tensor(data_rand['x'], dtype=torch.float32, device=device)
        u_train_constraint_data = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
        # 固定约束点
        data_fixation = scipy.io.loadmat(py_path + '\\data\\Minwindows_fixation_t_10.mat')
        t_train_fixation = torch.tensor(data_fixation['t'], dtype=torch.float32, device=device)
        x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
        u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
        
        return (x_train_pde, t_train_pde,
                t_train_initial, x_train_initial, u_train_initial, 
                t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                t_train_constraint_data, x_train_constraint_data, u_train_constraint_data,
                t_train_fixation, x_train_fixation, u_train_fixation)
    else:
        if big_windows_tag == False:
            '''除了[0,10]以外的小窗口'''
            # 初始条件数据点
            data_fp = scipy.io.loadmat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i-2)*(dT/2) + dT)) + '.mat')
            t_train_initial = torch.tensor(data_fp['t'] - 10, dtype=torch.float32, device=device)
            x_train_initial = torch.tensor(data_fp['x'], dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device)
            # 边界条件数据点
            t_train_boundary = (dT * torch.rand(N_train_boundary, 1)).to(device)
            x_train_boundary_2pi = 2 * np.pi * torch.ones((N_train_boundary, 1)).to(device)
            x_train_boundary_0 = torch.zeros((N_train_boundary, 1)).to(device)
            # PDE残差点
            x_train_pde = (2 * np.pi * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde = (dT * torch.rand(N_train_pde, 1)).to(device)
            x_train_pde.requires_grad_()
            t_train_pde.requires_grad_()
            # 范围数据约束点
            data_rand = scipy.io.loadmat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) + ').mat')
            u_train_constraint_rand = data_rand['u']
            x_train_constraint_rand = data_rand['x']
            t_train_constraint_rand = torch.linspace(0,dT,N_train_constraint).to(device).cpu().detach().numpy().reshape(-1, 1)
            u_train_constraint_rand = torch.from_numpy(u_train_constraint_rand).to(device,dtype = torch.float32)
            x_train_constraint_rand = torch.from_numpy(x_train_constraint_rand).to(device,dtype = torch.float32)
            t_train_constraint_rand = torch.from_numpy(t_train_constraint_rand).to(device,dtype = torch.float32)
            # x_train_constraint_rand = torch.tensor(data_rand['x'], dtype=torch.float32, device=device)
            # t_train_constraint_rand = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
            # u_train_constraint_rand = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
            # 固定数据约束点
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i-2)*(dT/2) + dT*2)) + '.mat')
            x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
            t_train_fixation = torch.tensor(data_fixation['t'] - 10, dtype=torch.float32, device=device)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            return (x_train_pde, t_train_pde,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                    x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
                    x_train_fixation, t_train_fixation, u_train_fixation)
        else:
            '''除了[0,20]以外的大窗口'''
            # 初始条件数据点
            data_fp = scipy.io.loadmat(py_path + '\\data\\Minwindows_initial_t_' + str(int((i-1)*(dT/2))) + '.mat')
            t_train_initial = torch.tensor(data_fp['t'], dtype=torch.float32, device=device)
            x_train_initial = torch.tensor(data_fp['x'], dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device)
            # 边界条件数据点
            t_train_boundary = (2 * dT * torch.rand(N_train_boundary, 1)).to(device)
            x_train_boundary_2pi = 2 * np.pi * torch.ones((N_train_boundary, 1)).to(device)
            x_train_boundary_0 = torch.zeros((N_train_boundary, 1)).to(device)
            # PDE残差点
            x_train_pde = (2 * np.pi * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
            x_train_pde.requires_grad_()
            t_train_pde.requires_grad_()
            # 范围数据约束点
            data_rand = scipy.io.loadmat(py_path + '\\data\\Minwindows_pre_data_t_(' + str(int((i-1)*(dT/2))) + ',' + str(int((i+1)*(dT/2))) + ').mat')
            x_train_constraint_rand = torch.tensor(data_rand['x'], dtype=torch.float32, device=device)
            t_train_constraint_rand = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
            u_train_constraint_rand = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
            # 固定数据约束点
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Minwindows_fixation_t_' + str(int((i+1)*(dT/2))) + '.mat')
            x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
            t_train_fixation = torch.tensor(data_fixation['t'], dtype=torch.float32, device=device)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            return (x_train_pde, t_train_pde,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                    x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
                    x_train_fixation, t_train_fixation, u_train_fixation)

# 定义模型验证函数
def verify(model: PINN, i: int, big_windows_tag: bool):
    model.eval()
    if i == 0:
        x = torch.linspace(0, 2 * torch.pi, N_train_constraint)
        t = torch.linspace(0, 10, N_train_constraint)
        T, X = torch.meshgrid(t, x, indexing='ij')
        X = X.reshape(-1, 1).to(device, dtype=torch.float32)
        T = T.reshape(-1, 1).to(device, dtype=torch.float32)
        real_u = torch.sin(X - β*T)
        uxt = model(X, T)
        real_u_np = real_u.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint)
        uxt_np = uxt.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint)
        Error = np.mean(np.abs(real_u_np - uxt_np))
        L2_error = np.linalg.norm((real_u_np - uxt_np).flatten(), 2) / np.linalg.norm(real_u_np.flatten(), 2)
        log_msg = f'窗口1：区间[0,10]  相对误差: {L2_error:.4e}  绝对误差: {Error:.4e}'
        print(log_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
        verify_data_dir = os.path.join(py_path, 'verify_data')
        os.makedirs(verify_data_dir, exist_ok=True)
        scipy.io.savemat(os.path.join(verify_data_dir, f'verify_data_window_{i+1}.mat'), {
            'x': X.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
            't': T.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
            'real_u': real_u_np,
            'uxt': uxt_np,
            'L2_error': L2_error,
            'abs_error': Error
        })
        x = torch.linspace(0, 2*np.pi, N_train_constraint).reshape(-1, 1).to(device)
        t = torch.linspace(0, dT, N_train_constraint).to(device).reshape(-1, 1)
        solution = model(x, t)
        scipy.io.savemat(py_path + '\\data\\Minwindows_pre_data_t_(0,10).mat', 
                        {'x': x.cpu().detach().numpy().reshape(-1, 1),
                        't': t.cpu().detach().numpy().reshape(-1, 1),
                        'u': solution.cpu().detach().numpy().reshape(-1, 1)})
        t_fp = torch.ones_like(x)*10
        u_fp = model(x, t_fp)
        scipy.io.savemat(py_path + '\\data\\Minwindows_fixation_t_10.mat', 
                        {'x': x.cpu().detach().numpy().reshape(-1, 1),
                        't': t_fp.cpu().detach().numpy().reshape(-1, 1),
                        'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
        x_line = torch.linspace(0, 2*np.pi, N_train_constraint).to(device)
        t_line = torch.linspace(0, 10, 100).to(device)
        X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
        solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
        scipy.io.savemat(py_path + '\\data\\All_pre_t_(0,10).mat',
                {'x': x_line.cpu().numpy(),
                't': t_line.cpu().numpy(),
                'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
        return
    else:
        if big_windows_tag:
            x = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t = torch.linspace((i-1)*(dT/2), (i-1)*(dT/2) + dT*2, N_train_constraint)
            X, T = torch.meshgrid(x, t)
            X = X.reshape(-1, 1).to(device, dtype=torch.float32)
            T = T.reshape(-1, 1).to(device, dtype=torch.float32)
            real_u = torch.sin(X - β*T)
            real_u_np = real_u.cpu().detach().numpy()
            x1 = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t1 = torch.linspace(0, 20, N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1).to(device, dtype=torch.float32)
            T1 = T1.reshape(-1, 1).to(device, dtype=torch.float32)
            uxt = model(X1, T1)
            uxt_np = uxt.cpu().detach().numpy()
            L2_error = np.linalg.norm((real_u_np - uxt_np).flatten(), 2) / np.linalg.norm(real_u_np.flatten(), 2)
            Error = np.mean(np.abs(real_u_np - uxt_np))
            log_msg = f'窗口{i+1}：区间[{int((i-1)*(dT/2))},{int((i-1)*(dT/2) + dT*2)}]  相对误差: {L2_error:.4e} 绝对误差: {Error:.4e}'
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            x1 = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t1 = torch.linspace((i-1)*(dT/2) + dT, (i-1)*(dT/2) + dT*2, N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1).to(device, dtype=torch.float32)
            T1 = T1.reshape(-1, 1).to(device, dtype=torch.float32)
            real_u1 = torch.sin(X1 - β*T1)
            real_u1_np = real_u1.cpu().detach().numpy()
            x2 = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t2 = torch.linspace(10, 20, N_train_constraint)
            X2, T2 = torch.meshgrid(x2, t2)
            X2 = X2.reshape(-1, 1).to(device, dtype=torch.float32)
            T2 = T2.reshape(-1, 1).to(device, dtype=torch.float32)
            uxt1 = model(X2, T2)
            uxt1_np = uxt1.cpu().detach().numpy()
            L2_error1 = np.linalg.norm((real_u1_np - uxt1_np).flatten(), 2) / np.linalg.norm(real_u1_np.flatten(), 2)
            Error1 = np.mean(np.abs(real_u1_np - uxt1_np))
            log_msg = f'窗口{i+1}：区间[{int((i-1)*(dT/2) + dT)},{int((i-1)*(dT/2) + dT*2)}]  相对误差: {L2_error1:.4e} 绝对误差: {Error1:.4e}'
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            verify_data_dir = os.path.join(py_path, 'verify_data')
            os.makedirs(verify_data_dir, exist_ok=True)
            scipy.io.savemat(os.path.join(verify_data_dir, f'verify_data_window_{i+1}_big.mat'), {
                'x': X.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                't': T.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                'real_u': real_u_np.reshape(N_train_constraint, N_train_constraint),
                'uxt': uxt_np.reshape(N_train_constraint, N_train_constraint),
                'L2_error': L2_error,
                'abs_error': Error,
                'x1': X1.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                't1': T1.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                'real_u1': real_u1_np.reshape(N_train_constraint, N_train_constraint),
                'uxt1': uxt1_np.reshape(N_train_constraint, N_train_constraint),
                'L2_error1': L2_error1,
                'abs_error1': Error1
            })
            x = torch.linspace(0, 2 * torch.pi, N_train_constraint).to(device).reshape(-1, 1)
            t = torch.linspace(10, 20, N_train_constraint).to(device).reshape(-1, 1)
            solution = model(x, t)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) + ').mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1), 
                            't': t.cpu().detach().numpy().reshape(-1, 1),
                            'u': solution.cpu().detach().numpy().reshape(-1, 1)})
            t_fp = torch.ones_like(x) * 20
            u_fp = model(x, t_fp)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i-1)*(dT/2) + dT*2)) + '.mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1),
                            't': t_fp.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
            t_0 = torch.ones_like(x) * 10
            u_0 = model(x, t_0)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i-1)*(dT/2) + dT)) + '.mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1),
                            't': t_0.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_0.cpu().detach().numpy().reshape(-1, 1)})
            if i == 17:
                x_line = torch.linspace(0, 2*np.pi, N_train_constraint).to(device)
                t_line = torch.linspace(10,20, 100).to(device)
                X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
                solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
                scipy.io.savemat(py_path + '\\data\\All_pre_t_(90,100).mat',
                    {'x': x_line.cpu().numpy(),
                    't': t_line.cpu().numpy(),
                    'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
            return
        else:
            x = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t = torch.linspace((i-2)*(dT/2) + dT, (i-2)*(dT/2) + dT*2, N_train_constraint)
            X, T = torch.meshgrid(x, t)
            X = X.reshape(-1, 1).to(device, dtype=torch.float32)
            T = T.reshape(-1, 1).to(device, dtype=torch.float32)
            real_u3 = torch.sin(X - β*T)
            real_u3_np = real_u3.cpu().detach().numpy()
            x1 = torch.linspace(0, 2 * torch.pi, N_train_constraint)
            t1 = torch.linspace(0, 10, N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1).to(device, dtype=torch.float32)
            T1 = T1.reshape(-1, 1).to(device, dtype=torch.float32)
            uxt3 = model(X1, T1)
            uxt3_np = uxt3.cpu().detach().numpy()
            L2_error3 = np.linalg.norm((real_u3_np - uxt3_np).flatten(), 2) / np.linalg.norm(real_u3_np.flatten(), 2)
            Error3 = np.mean(np.abs(real_u3_np - uxt3_np))
            log_msg = f'窗口{i+1}：区间[{int((i-2)*(dT/2) + dT)},{int((i-2)*(dT/2) + dT*2)}]  相对误差: {L2_error3:.4e} 绝对误差: {Error3:.4e}'
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            verify_data_dir = os.path.join(py_path, 'verify_data')
            os.makedirs(verify_data_dir, exist_ok=True)
            scipy.io.savemat(os.path.join(verify_data_dir, f'verify_data_window_{i+1}_small.mat'), {
                'x': X.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                't': T.cpu().detach().numpy().reshape(N_train_constraint, N_train_constraint),
                'real_u': real_u3_np.reshape(N_train_constraint, N_train_constraint),
                'uxt': uxt3_np.reshape(N_train_constraint, N_train_constraint),
                'L2_error': L2_error3,
                'abs_error': Error3
            })
            x = torch.linspace(0, 2 * torch.pi, N_train_constraint).to(device).reshape(-1, 1)
            t = torch.linspace(0, 10, N_train_constraint).to(device).reshape(-1, 1)
            solution = model(x, t)
            scipy.io.savemat(py_path + '\\data\\Minwindows_pre_data_t_(' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) + ').mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1), 
                            't': t.cpu().detach().numpy().reshape(-1, 1),
                            'u': solution.cpu().detach().numpy().reshape(-1, 1)})
            t_fp = torch.ones_like(x) * 10
            u_fp = model(x, t_fp)
            scipy.io.savemat(py_path + '\\data\\Minwindows_fixation_t_' + str(int((i-2)*(dT/2) + dT*2)) + '.mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1),
                            't': t_fp.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
            t_0 = torch.ones_like(x) * 0
            u_0 = model(x, t_0)
            scipy.io.savemat(py_path + '\\data\\Minwindows_initial_t_' + str(int((i-2)*(dT/2) + dT)) + '.mat',
                            {'x': x.cpu().detach().numpy().reshape(-1, 1),
                            't': t_0.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_0.cpu().detach().numpy().reshape(-1, 1)})
            x_line = torch.linspace(0, 2*np.pi, N_train_constraint).to(device)
            t_line = torch.linspace(0, 10, 100).to(device)
            X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
            solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
            scipy.io.savemat(py_path + '\\data\\All_pre_t_(' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) + ').mat',
                {'x': x_line.cpu().numpy(),
                't': t_line.cpu().numpy(),
                'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
            return

# 定义闭包函数
def closure(model: PINN,i: int,lbfgs_optimizer,
                t_train_initial, x_train_initial, u_train_initial,
                t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                t_train_PDE, x_train_pde,
                # 默认参数，i=0时不使用
                t_train_constraint = None,x_train_constraint = None,u_train_constraint = None,
                t_train_fixation = None,x_train_fixation = None,u_train_fixation = None):
    # 每轮迭代开始的时候清零梯度
    lbfgs_optimizer.zero_grad()
    x_train_pde.requires_grad_()
    t_train_PDE.requires_grad_()
    
    loss_pde = pde_loss(model, x_train_pde, t_train_PDE)
    loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
    loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
    total_loss = loss_pde + loss_initial + loss_boundary
    # i=0的时候为经典PINN，不包含约束点
    if i != 0:
        if x_train_constraint is not None and t_train_constraint is not None and u_train_constraint is not None:
            loss_constraint = prev_loss(model, x_train_constraint, t_train_constraint, u_train_constraint)
            total_loss += loss_constraint
        if x_train_fixation is not None and t_train_fixation is not None and u_train_fixation is not None:
            loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
            total_loss += loss_fixation
    # 反向传播
    total_loss.backward()
    return total_loss

# def closure_1(i,iteration,model,lbfgs_optimizer,
#             loss_total,loss_pde,loss_ic,loss_bc,
#             partial_losses,
#             partial_loss_pde,
#             partial_loss_ic,
#             partial_loss_bc,
#             partial_gradient,
#             loss_data=None,loss_fixation = None,
#             partial_loss_rd = None,
#             partial_loss_fp = None
#             ):
#     # global iteration  # 声明iteration为全局变量，这样我们可以在函数内部修改它
#     lbfgs_optimizer.zero_grad()
#     if i == 0:
#         partial_losses.append(loss_total.item())
#         partial_loss_pde.append(loss_pde.item())
#         partial_loss_ic.append(loss_ic.item())
#         partial_loss_bc.append(loss_bc.item())
#         grad_norm = 0
#         for param in model.parameters():
#             if param.grad is not None:
#                 grad_norm += param.grad.data.norm(2).item()
#         gradient_history.append(grad_norm)
#         print(f"   lbfgs 窗口[0,10] 迭代数: {iteration} | "
#                     f"总loss: {loss_total.item():.4e} | "
#                     f"PDE: {loss_pde.item():.4e} | "
#                     f"边界: {loss_bc.item():.4e} | "
#                     f"初始: {loss_ic.item():.4e}"
#                 )
#         loss_total.backward()
#         iteration += 1
#         return loss_total

# 定义绘图函数
def plot(i, h, t,
        Total_losses, PDE_losses, Initial_losses, Boundary_losses,
        gradient_norms, Rand_losses=None, Fp_losses=None):

    if Rand_losses is None:
        Rand_losses = []
    if Fp_losses is None:
        Fp_losses = []

    # ===== Loss =====
    plt.figure(figsize=(10, 6))
    plt.yscale('log')

    plt.plot(Total_losses, label='Total Loss')
    plt.plot(PDE_losses, label='PDE Loss')
    plt.plot(Initial_losses, label='Initial Condition Loss')
    plt.plot(Boundary_losses, label='Boundary Loss')

    if len(Rand_losses) > 0:
        plt.plot(Rand_losses, label='Constraint Loss')
    if len(Fp_losses) > 0:
        plt.plot(Fp_losses, label='Fixation Loss')

    plt.axvline(x=adam_epochs[i], linestyle='--', linewidth=1.2)

    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    plt.title(f'Training Loss ({int(h)}, {int(t)})')
    plt.legend()
    plt.tight_layout()

    plt.savefig(os.path.join(py_path, 'images', f'loss_en_({int(h)},{int(t)}).png'))
    plt.close()

    # ===== Gradient =====
    plt.figure(figsize=(8, 4))
    plt.plot(gradient_norms)

    plt.xlabel("Epoch")
    plt.ylabel("Gradient Norm (L2)")
    plt.title("Gradient Norm During Training")

    plt.yscale('log')
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(os.path.join(py_path, 'images', f'grad_en_({int(h)},{int(t)}).png'))
    plt.close()

# 定义训练函数
def train_tactic(i: int):
    partial_losses = []
    partial_loss_pde = []
    partial_loss_ic = []
    partial_loss_bc = []
    partial_loss_rd = []
    partial_loss_fp = []
    partial_gradient = []
    
    '''1、根据当前窗口序号,确定初始化的模型'''
    model = PINN().to(device)
    if i%2 == 1:
        state = torch.load(os.path.join(py_path, 'model', f'model_({int(((i-3)*(dT/2) + dT))},{int(((i-3)*(dT/2) + dT*2))}).pth'),map_location=device)
        model.load_state_dict(state)
    # 模型切换至训练模式
    model.train()
    # 实例化优化器
    adam_optimizer = SOAP(model.parameters(), lr=0.001)
    lbfgs_optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100, history_size=100, line_search_fn='strong_wolfe')
    # 以窗口序号确定当前训练策略
    if i == 0:
        '''第一个窗口为经典PINN训练策略'''
        # 窗口一的初始条件数据点
        t_train_initial = torch.zeros((N_train_initial,1),device=device)
        x_train_initial = 2 * np.pi * torch.rand(N_train_initial, 1, device=device)
        u_train_initial = torch.sin(x_train_initial)
        # 窗口一的边界条件数据点
        t_train_boundary = (dT * torch.rand(N_train_boundary, 1)).to(device)
        x_train_boundary_2pi = 2 * np.pi * torch.ones((N_train_boundary, 1)).to(device)
        x_train_boundary_0 = torch.zeros((N_train_boundary, 1)).to(device)
        # 窗口一的内部数据点，t范围[0,dT]
        t_train_pde = (dT * torch.rand(N_train_boundary, 1)).to(device)
        x_train_pde = 2 * np.pi * torch.rand(N_train_pde, 1, device=device)
        t_train_pde.requires_grad_()
        x_train_pde.requires_grad_()
        # 窗口一不包含前向约束数据点
        print("开始训练窗口1")
        for adam_epoch in range(adam_epochs[i]):
            # 梯度清零
            adam_optimizer.zero_grad()
            '''损失计算'''
            # 初始条件损失
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            # 边界条件损失
            loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
            # PDE损失
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            # 总损失
            loss_total = loss_initial + loss_boundary + loss_pde
            loss_total.backward()
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
                        # 记录梯度
            gradient_history.append(grad_norm)
            # 记录loss
            loss_history.append(loss_total.item())
            # 损失图像
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm) 
            # 更新模型参数
            adam_optimizer.step()
            # 打印训练信息
            if adam_epoch % 2000 == 0:
                log_msg = (
                    f"    SOAP 窗口[0,10] Epoch {adam_epoch:5d} | "
                    f"总loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"边界: {loss_boundary.item():.4e} | "
                    f"初始: {loss_initial.item():.4e}"
                )
                print(log_msg)  # 打印到终端
                with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                    f.write(log_msg + "\n")
        # iteration = 0
        # lbfgs_optimizer.step(lambda: closure_1(i,iteration,model,lbfgs_optimizer,
        #     loss_total,loss_pde,loss_initial,loss_boundary,
        #     partial_losses,
        #     partial_loss_pde,
        #     partial_loss_ic,
        #     partial_loss_bc,
        #     partial_gradient,
        #     loss_data=None,loss_fixation = None,
        #     partial_loss_rd = None,
        #     partial_loss_fp = None
        #     ))
        # lbfgs训练
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(
                        lambda: closure(model,i,lbfgs_optimizer,
                                        t_train_initial, x_train_initial, u_train_initial,
                                        t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                                        t_train_pde, x_train_pde))
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
            loss_total = loss_initial + loss_boundary + loss_pde
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            # 记录loss
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm) 
            # 打印训练信息
            if lbfgs_epoch % 1000 == 0:
                log_msg = (
                    f"   lbfgs 窗口[0,10] Epoch {lbfgs_epoch:5d} | "
                    f"总loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"边界: {loss_boundary.item():.4e} | "
                    f"初始: {loss_initial.item():.4e}"
                )
                print(log_msg)  # 打印到终端
                with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                    f.write(log_msg + "\n")
        # 保存训练好的模型
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,10).pth'))
        plot(0,0,10,partial_losses,partial_loss_pde,partial_loss_ic,partial_loss_bc,partial_gradient)
        # 验证模型效果
        verify(model,i,False)
    elif i == 1:
        '''第二个窗口为首个大窗口'''
        # 采集数据
        (x_train_pde, t_train_pde,
        t_train_initial, x_train_initial, u_train_initial, 
        t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
        t_train_constraint_data, x_train_constraint_data, u_train_constraint_data,
        t_train_fixation, x_train_fixation, u_train_fixation
        ) = generate_data(i,big_windows_tag=True)
        print("开始训练窗口2")
        # assert x_train_initial.shape == t_train_initial.shape == u_train_initial.shape, "初始条件张量维度不一致"
        # assert x_train_boundary_0.shape == t_train_boundary.shape == x_train_boundary_2pi.shape, "边界条件张量维度不一致"
        # assert x_train_pde.shape == t_train_pde.shape, "PDE张量维度不一致"
        # assert t_train_constraint_data.shape == x_train_constraint_data.shape == u_train_constraint_data.shape, "前向约束张量维度不一致"
        # assert t_train_fixation.shape == x_train_fixation.shape == u_train_fixation.shape, "固定约束张量维度不一致"
        for adam_epoch in range(adam_epochs[i]):
            # 梯度清零
            adam_optimizer.zero_grad()
            '''损失计算'''
            # 初始条件损失
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            # 边界条件损失
            loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
            # PDE损失
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            # 约束数据点损失
            loss_data = prev_loss(model,x_train_constraint_data,t_train_constraint_data, u_train_constraint_data)
            # 固定约束点损失
            loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
            # 总损失
            loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
            loss_total.backward()
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            # 记录梯度
            gradient_history.append(grad_norm)
            # 记录loss
            loss_history.append(loss_total.item())
            # 损失图像
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm) 
            partial_loss_fp.append(loss_fixation.item())
            partial_loss_rd.append(loss_data.item())
            # 更新模型参数
            adam_optimizer.step()
            # 打印训练信息
            if adam_epoch % 2000 == 0:
                log_msg = (
                    f"    SOAP 窗口[0,20] Epoch {adam_epoch:5d} | "
                    f"总loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"边界: {loss_boundary.item():.4e} | "
                    f"初始: {loss_initial.item():.4e} | "
                    f"约束: {loss_data.item():.4e} | "
                    f"固定: {loss_fixation.item():.4e}"
                )
                print(log_msg)  # 打印到终端
                with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                    f.write(log_msg + "\n")
        # lbfgs训练
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(lambda: closure(
                        model,i,lbfgs_optimizer,
                        t_train_initial, x_train_initial, u_train_initial, 
                        t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                        t_train_pde,x_train_pde, 
                        t_train_constraint_data, x_train_constraint_data, u_train_constraint_data,
                        t_train_fixation, x_train_fixation, u_train_fixation))
            # 初始条件损失
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            # 边界条件损失
            loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
            # PDE损失
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            # 约束数据点损失
            loss_data = prev_loss(model,x_train_constraint_data,t_train_constraint_data, u_train_constraint_data)
            # 固定约束点损失
            loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
            # 总损失
            loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            # 记录loss
            loss_history.append(loss_total.item())
            # 损失图像
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm) 
            partial_loss_fp.append(loss_fixation.item())
            partial_loss_rd.append(loss_data.item())
            # 打印训练信息
            if lbfgs_epoch % 1000 == 0:
                log_msg = (
                    f"   lbfgs 窗口[0,20] Epoch {lbfgs_epoch:5d} | "
                    f"总loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"边界: {loss_boundary.item():.4e} | "
                    f"初始: {loss_initial.item():.4e} | "
                    f"约束: {loss_data.item():.4e} | "
                    f"固定: {loss_fixation.item():.4e}"
                )
                print(log_msg)  # 打印到终端
                with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                    f.write(log_msg + "\n")
        # 保存训练好的模型
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,20).pth'))
        plot(1,0,20,partial_losses,partial_loss_pde,partial_loss_ic,partial_loss_bc,partial_gradient,partial_loss_rd,partial_loss_fp)
        # 验证模型效果
        verify(model,i,True)
    else:
        # 后面依次为小、大窗口交替训练
        if i%2 == 0:
            '''i为偶数时,本轮窗口为小窗口'''
            # 采集数据
            (x_train_pde, t_train_pde,
            t_train_initial, x_train_initial, u_train_initial, 
            t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
            x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
            x_train_fixation, t_train_fixation, u_train_fixation
            ) = generate_data(i,big_windows_tag=False)
            print("开始训练窗口" + str(i+1))
            for adam_epoch in range(adam_epochs[i]):
                # 梯度清零
                adam_optimizer.zero_grad()
                '''损失计算'''
                # 初始条件损失
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                # 边界条件损失
                loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
                # PDE损失
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                # 范围约束点
                loss_data = prev_loss(model,x_train_constraint_rand,t_train_constraint_rand,u_train_constraint_rand)
                # 固定约束点
                loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
                # 总损失
                loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
                loss_total.backward()
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                # 损失图像
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm) 
                partial_loss_fp.append(loss_fixation.item())
                partial_loss_rd.append(loss_data.item())
                # 记录梯度
                gradient_history.append(grad_norm)
                # 记录loss
                loss_history.append(loss_total.item())
                # 更新模型参数
                adam_optimizer.step()
                # 打印训练信息
                if adam_epoch % 2000 == 0:
                    log_msg = (f"    SOAP 窗口[{int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}] Epoch {adam_epoch:5d} | "
                            f"总loss: {loss_total.item():.4e} | "
                            f"PDE: {loss_pde.item():.4e} | "
                            f"边界: {loss_boundary.item():.4e} | "
                            f"初始: {loss_initial.item():.4e} | "
                            f"约束: {loss_data.item():.4e} | "
                            f"固定: {loss_fixation.item():.4e}")
                    print(log_msg)  # 打印到终端
                    with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                        f.write(log_msg + "\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(
                            model,i,lbfgs_optimizer,
                            t_train_initial, x_train_initial, u_train_initial, 
                            t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                            t_train_pde,x_train_pde, 
                            t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand,
                            t_train_fixation, x_train_fixation, u_train_fixation))
                # 初始条件损失
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                # 边界条件损失
                loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
                # PDE损失
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                # 约束数据点损失
                loss_data = prev_loss(model,x_train_constraint_rand,t_train_constraint_rand, u_train_constraint_rand)
                # 固定约束点损失
                loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
                # 总损失
                loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                # 记录loss
                loss_history.append(loss_total.item())
                # 损失图像
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm) 
                partial_loss_fp.append(loss_fixation.item())
                partial_loss_rd.append(loss_data.item())
                # 打印训练信息
                if lbfgs_epoch % 1000 == 0:
                    log_msg =(f"   lbfgs 窗口[{int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}] Epoch {lbfgs_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)  # 打印到终端
                    with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                        f.write(log_msg + "\n")
            # 保存训练好的模型
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}).pth'))
            plot(i,(i-2)*(dT/2) + dT,(i-2)*(dT/2) + dT*2,partial_losses,partial_loss_pde,partial_loss_ic,partial_loss_bc,partial_gradient,partial_loss_rd,partial_loss_fp)
            # 验证模型效果
            verify(model,i,False)
        elif i%2 == 1:
            '''i为奇数时,本轮窗口为大窗口'''
            # 采集数据
            (x_train_pde, t_train_pde,
            t_train_initial, x_train_initial, u_train_initial, 
            t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
            x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
            x_train_fixation, t_train_fixation, u_train_fixation
            ) = generate_data(i,big_windows_tag=True)
            print("开始训练窗口" + str(i+1))
            for adam_epoch in range(adam_epochs[i]):
                # 梯度清零
                adam_optimizer.zero_grad()
                '''损失计算'''
                # 初始条件损失
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                # 边界条件损失
                loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
                # PDE损失
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                # 范围约束点
                loss_data = prev_loss(model,x_train_constraint_rand,t_train_constraint_rand,u_train_constraint_rand)
                # 固定约束点
                loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
                # 总损失
                loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
                loss_total.backward()
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                # 记录梯度
                gradient_history.append(grad_norm)
                # 记录loss
                loss_history.append(loss_total.item())
                # 损失图像
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm) 
                partial_loss_fp.append(loss_fixation.item())
                partial_loss_rd.append(loss_data.item())
                # 更新模型参数
                adam_optimizer.step()
                # 打印训练信息
                if adam_epoch % 2000 == 0:
                    log_msg =(f"    SOAP 窗口[{int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}] Epoch {adam_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}")
                    print(log_msg)  # 打印到终端
                    with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                        f.write(log_msg + "\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(
                            model,i,lbfgs_optimizer,
                            t_train_initial, x_train_initial, u_train_initial, 
                            t_train_boundary, x_train_boundary_2pi, x_train_boundary_0,
                            t_train_pde,x_train_pde, 
                            t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand,
                            t_train_fixation, x_train_fixation, u_train_fixation))
                # 初始条件损失
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                # 边界条件损失
                loss_boundary = bc_loss(model,x_train_boundary_0,t_train_boundary,x_train_boundary_2pi)
                # PDE损失
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                # 约束数据点损失
                loss_data = prev_loss(model,x_train_constraint_rand,t_train_constraint_rand, u_train_constraint_rand)
                # 固定约束点损失
                loss_fixation = prev_loss(model,x_train_fixation,t_train_fixation,u_train_fixation)
                # 总损失
                loss_total = loss_initial + loss_boundary + loss_pde + loss_data + loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                # 记录loss
                loss_history.append(loss_total.item())
                # 损失图像
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm) 
                partial_loss_fp.append(loss_fixation.item())
                partial_loss_rd.append(loss_data.item())
                # 打印训练信息
                if lbfgs_epoch % 1000 == 0:
                    log_msg =(f"   lbfgs 窗口[{int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}] Epoch {lbfgs_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)  # 打印到终端
                    with open(log_file, "a", encoding="utf-8") as f:  # 追加写入文件
                        f.write(log_msg + "\n")
            # 保存训练好的模型
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}).pth'))
            plot(i,(i-1)*(dT/2),(i-1)*(dT/2) + dT*2,partial_losses,partial_loss_pde,partial_loss_ic,partial_loss_bc,partial_gradient,partial_loss_rd,partial_loss_fp)
            # 验证模型效果
            verify(model,i,True)

def main():
    # 主函数
    start_time = time.time()
    plt.rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    # with open(os.devnull, 'w') as f, contextlib.redirect_stderr(f):
    #     plt.plot([0, 1], [0, -1])
    #     plt.title("Test − Minus Sign")
    #     plt.show()
    # 创建数据和模型保存目录
    os.makedirs( py_path + '\data', exist_ok=True)
    os.makedirs( py_path + '\model', exist_ok=True)
    os.makedirs( py_path + '\images', exist_ok=True)
    # 训练开始(N个区间需要训练2(N-1)次)
    for i in range(2*(N-1)):
        # 训练当前窗口
        train_tactic(i)
    # 输出总训练时间
    total_time = (time.time() - start_time) / 3600
    log_msg = f'===== 训练完成=====\n总训练时间: {total_time} 个小时'
    print(log_msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_msg)

if __name__ == "__main__":
    # 创建列表存储历史损失
    loss_history = []
    # 创建列表存储梯度信息
    gradient_history = []
    main()