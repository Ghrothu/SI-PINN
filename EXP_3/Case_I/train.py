import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
import warnings
import scipy
import csv
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")
py_path = os.path.dirname(os.path.abspath(__file__))
# 定义保存日志的文件路径
log_dir = py_path + '\logs'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_log.txt")
# 梯度记录日志
gradnorm_log_file = os.path.join(log_dir, "gradnorm_log.txt")
with open(log_file, "w", encoding="utf-8") as f:
    f.write("训练日志开始\n")
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_train_initial = 4000
N_train_boundary = 4000
N_train_pde = 4000
N_train_constraint = 1000
# 训练参数设置
adam_epochs=[30000,30000,30000,30000,30000,
            30000,30000,30000,30000,30000,
            30000,30000,30000,30000,30000,
            30000,30000,30000]
lbfgs_epochs=[5000,5000,5000,5000,5000,
            5000,5000,5000,5000,5000,
            5000,5000,5000,5000,5000,
            5000,5000,5000]
# 参数设置
T = 100
ϵ = 0.12
μ = 8e-4
a = 5
c = 3/2
dT = 10
N = int(T / dT)

class PINN(torch.nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.layer1 = torch.nn.Linear(2, 60)
        self.layer2 = torch.nn.Linear(60, 60)
        self.layer3 = torch.nn.Linear(60, 60)
        self.layer4 = torch.nn.Linear(60, 60)
        self.layer5 = torch.nn.Linear(60, 60)
        self.layer6 = torch.nn.Linear(60, 60)
        self.layer7 = torch.nn.Linear(60, 60)
        self.layer8 = torch.nn.Linear(60, 60)
        self.layer9 = torch.nn.Linear(60, 1)

    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        x = torch.tanh(self.layer1(inputs))
        x = torch.tanh(self.layer2(x))
        x = torch.tanh(self.layer3(x))
        x = torch.tanh(self.layer4(x))
        x = torch.tanh(self.layer5(x))
        x = torch.tanh(self.layer6(x))
        x = torch.tanh(self.layer7(x))
        x = torch.tanh(self.layer8(x))

        return self.layer9(x)
# 定义sech函数
def sech(x):
    return 1 / torch.cosh(x)

# 解析解
def analytical_solution(t, x):
    # 计算解析解 u(t,x) = (c/2) * sech²[√(c/2) * (5x - ct/10 - a)]
    # sqrt_c2 = torch.sqrt(torch.tensor(c/2.0))
    # inside = sqrt_c2 * (5*x - (c*t)/10 - a)
    return (c/2) * sech((torch.sqrt(torch.tensor(c))/2) * (5*x - 1/10 * c * t - a)) ** 2

# PDE残差损失计算
def pde_loss(model: PINN, x_pde, t_pde):
    x_pde.requires_grad_(True)
    t_pde.requires_grad_(True)
    u_pde = model(x_pde,t_pde)
    du_dt = torch.autograd.grad(u_pde.sum(),t_pde,create_graph=True)[0]
    du_dx = torch.autograd.grad(u_pde.sum(),x_pde,create_graph=True)[0]
    d2u_dx2 = torch.autograd.grad(du_dx.sum(),x_pde,create_graph=True)[0]
    d3u_dx3 = torch.autograd.grad(d2u_dx2.sum(),x_pde,create_graph=True)[0]
    residual = du_dt + ϵ*u_pde*du_dx + μ*d3u_dx3
    loss_pde = torch.mean(residual**2)
    return loss_pde

# 初始条件损失计算
def init_loss(model: PINN, x_ic, t_ic, u_ic):
    u_ic_pred = model(x_ic, t_ic)
    residual = u_ic_pred - u_ic
    loss_init = torch.mean((residual) ** 2)
    return loss_init

# 边界条件损失计算
def bc_loss(model, u_bcL, u_bcR, t_bc):
    u_left = model(torch.zeros_like(t_bc),t_bc)
    u_right = model(5*torch.ones_like(t_bc), t_bc)
    loss_bc_left = torch.mean((u_left - u_bcL) ** 2)
    loss_bc_right = torch.mean((u_right - u_bcR) ** 2)
    residual = loss_bc_left + loss_bc_right
    return residual

# 历史解约束损失计算
def prev_loss(model: PINN, x_prev, t_prev, u_prev):
    u_prev_pred = model(x_prev, t_prev)
    residual = u_prev_pred - u_prev
    loss_prev = torch.mean((residual) ** 2)
    return loss_prev

# 数据生成函数
def generate_data(i: int, big_windows_tag: bool):
    if i == 1:
        # 第二个窗口[0,20]
        x_train_pde = (5 * torch.rand(N_train_pde, 1)).to(device)
        t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
        x_train_pde.requires_grad_()
        t_train_pde.requires_grad_()
        t_train_initial = torch.zeros((N_train_initial,1),device=device)
        x_train_initial = 5 * torch.rand(N_train_initial, 1, device=device)
        u_train_initial = (c / 2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * x_train_initial - a)) ** 2
        t_train_boundary = (2 * dT * torch.rand(N_train_boundary, 1)).to(device)
        x_train_boundary_r = 5 * torch.ones((N_train_boundary, 1)).to(device)
        x_train_boundary_l = torch.zeros((N_train_boundary, 1)).to(device)
        data_rand = scipy.io.loadmat(py_path + '\\data\\Minwindows_pre_data_t_(0,10).mat')
        t_train_constraint_data = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
        x_train_constraint_data = torch.tensor(data_rand['x'], dtype=torch.float32, device=device)
        u_train_constraint_data = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
        data_fixation = scipy.io.loadmat(py_path + '\\data\\Minwindows_fixation_t_10.mat')
        t_train_fixation = torch.tensor(data_fixation['t'], dtype=torch.float32, device=device)
        x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
        u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
        
        return (x_train_pde, t_train_pde,
                t_train_initial, x_train_initial, u_train_initial, 
                t_train_boundary, x_train_boundary_r, x_train_boundary_l,
                t_train_constraint_data, x_train_constraint_data, u_train_constraint_data,
                t_train_fixation, x_train_fixation, u_train_fixation)
    else:
        if not big_windows_tag:
            '''除了[0,10]以外的小窗口'''
            data_fp = scipy.io.loadmat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i-2)*(dT/2) + dT)) + '.mat')
            t_train_initial = torch.tensor(data_fp['t'] - 10, dtype=torch.float32, device=device)
            x_train_initial = torch.tensor(data_fp['x'], dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device)
            t_train_boundary = (dT * torch.rand(N_train_boundary, 1)).to(device)
            x_train_boundary_r = 5 * torch.ones((N_train_boundary, 1)).to(device)
            x_train_boundary_l = torch.zeros((N_train_boundary, 1)).to(device)
            x_train_pde = (5 * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde = (dT * torch.rand(N_train_pde, 1)).to(device)
            x_train_pde.requires_grad_()
            t_train_pde.requires_grad_()
            data_rand = scipy.io.loadmat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) + ').mat')
            u_train_constraint_rand = data_rand['u']
            x_train_constraint_rand = data_rand['x']
            t_train_constraint_rand = torch.linspace(0,dT,N_train_constraint).to(device).cpu().detach().numpy().reshape(-1, 1)
            u_train_constraint_rand = torch.from_numpy(u_train_constraint_rand).to(device,dtype=torch.float32)
            x_train_constraint_rand = torch.from_numpy(x_train_constraint_rand).to(device,dtype=torch.float32)
            t_train_constraint_rand = torch.from_numpy(t_train_constraint_rand).to(device,dtype=torch.float32)
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i-2)*(dT/2) + dT*2)) + '.mat')
            x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
            t_train_fixation = torch.tensor(data_fixation['t'] - 10, dtype=torch.float32, device=device)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            return (x_train_pde, t_train_pde,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, x_train_boundary_r, x_train_boundary_l,
                    x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
                    x_train_fixation, t_train_fixation, u_train_fixation)
        else:
            '''除了[0,20]以外的大窗口'''
            data_fp = scipy.io.loadmat(py_path + '\\data\\Minwindows_initial_t_' + str(int((i-1)*(dT/2))) + '.mat')
            t_train_initial = torch.tensor(data_fp['t'], dtype=torch.float32, device=device)
            x_train_initial = torch.tensor(data_fp['x'], dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device)
            t_train_boundary = (2 * dT * torch.rand(N_train_boundary, 1)).to(device)
            x_train_boundary_r = 5 * torch.ones((N_train_boundary, 1)).to(device)
            x_train_boundary_l = torch.zeros((N_train_boundary, 1)).to(device)
            x_train_pde = (5 * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
            x_train_pde.requires_grad_()
            t_train_pde.requires_grad_()
            data_rand = scipy.io.loadmat(py_path + '\\data\\Minwindows_pre_data_t_(' + str(int((i-1)*(dT/2))) + ',' + str(int((i+1)*(dT/2))) + ').mat')
            x_train_constraint_rand = torch.tensor(data_rand['x'], dtype=torch.float32, device=device)
            t_train_constraint_rand = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
            u_train_constraint_rand = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Minwindows_fixation_t_' + str(int((i+1)*(dT/2))) + '.mat')
            x_train_fixation = torch.tensor(data_fixation['x'], dtype=torch.float32, device=device)
            t_train_fixation = torch.tensor(data_fixation['t'], dtype=torch.float32, device=device)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            return (x_train_pde, t_train_pde,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, x_train_boundary_r, x_train_boundary_l,
                    x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
                    x_train_fixation, t_train_fixation, u_train_fixation)

# 定义模型验证函数
def verify(model, i, big_windows_tag):
    model.eval()
    if i == 0:
        x = torch.linspace(0,5, N_train_constraint)
        t = torch.linspace(0,10, N_train_constraint)
        T, X = torch.meshgrid(t, x, indexing='ij')
        X = X.reshape(-1, 1).to(device, dtype=torch.float32)
        T = T.reshape(-1, 1).to(device, dtype=torch.float32)
        real_u = (c / 2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * X - 1 / 10 * c * T - a)) ** 2
        uxt = model(X,T)
        real_u = real_u.cpu().detach().numpy()
        uxt = uxt.cpu().detach().numpy()
        Error = np.mean(np.abs(real_u - uxt))
        L2_error = np.linalg.norm((real_u - uxt).flatten(), 2) / np.linalg.norm(real_u.flatten(), 2)
        log_msg = f'窗口1：区间[0,10]  相对误差: {L2_error:.4e}  绝对误差: {Error:.4e}'
        print(log_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
        x = torch.linspace(0, 5,N_train_constraint).reshape(-1, 1).to(device)
        t = torch.linspace(0,dT,N_train_constraint).to(device)
        t = t.unsqueeze(1)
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
        x_line = torch.linspace(0, 5, N_train_constraint).to(device)
        t_line = torch.linspace(0, dT, 100).to(device)
        X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
        solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
        scipy.io.savemat(py_path + '\\data\\All_pre_t_(0,10).mat',
                {'x': x_line.cpu().numpy(),
                't': t_line.cpu().numpy(),
                'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
        return
    else:
        if big_windows_tag == True:
            x = torch.linspace(0,5,N_train_constraint)
            t = torch.linspace((i-1)*(dT/2),(i-1)*(dT/2) + dT*2,N_train_constraint)
            X, T = torch.meshgrid(x,t)
            X = X.reshape(-1, 1)
            T = T.reshape(-1, 1)
            X = X.to(device, dtype=torch.float32)
            T = T.to(device, dtype=torch.float32)
            real_u = analytical_solution(T,X)
            real_u = real_u.cpu().detach().numpy()
            x1 = torch.linspace(0,5,N_train_constraint)
            t1 = torch.linspace(0,20,N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1)
            T1 = T1.reshape(-1, 1)
            X1 = X1.to(device, dtype=torch.float32)
            T1 = T1.to(device, dtype=torch.float32)
            uxt = model(X1, T1)
            uxt = uxt.cpu().detach().numpy()
            L2_error = np.linalg.norm((real_u - uxt).flatten(), 2) / np.linalg.norm(real_u.flatten(), 2)
            Error = np.mean(np.abs(real_u - uxt))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2))) + ',' + str(int((i-1)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error) + '绝对误差: %e' % (Error))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            x1 = torch.linspace(0,5,N_train_constraint)
            t1 = torch.linspace((i-1)*(dT/2) + dT,(i-1)*(dT/2) + dT*2,N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1)
            T1 = T1.reshape(-1, 1)
            X1 = X1.to(device, dtype=torch.float32)
            T1 = T1.to(device, dtype=torch.float32)
            real_u1 = analytical_solution(T1,X1)
            real_u1 = real_u1.cpu().detach().numpy()
            x1 = torch.linspace(0,5,N_train_constraint)
            t1 = torch.linspace(10,20,N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1)
            T1 = T1.reshape(-1, 1)
            X1 = X1.to(device, dtype=torch.float32)
            T1 = T1.to(device, dtype=torch.float32)
            uxt1 = model(X1, T1)
            uxt1 = uxt1.cpu().detach().numpy()
            L2_error1 = np.linalg.norm((real_u1 - uxt1).flatten(), 2) / np.linalg.norm(real_u1.flatten(), 2)
            Error1 = np.mean(np.abs(real_u1 - uxt1))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error1) + '绝对误差: %e' % (Error1))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            x = torch.linspace(0,5,N_train_constraint).to(device)
            t = torch.linspace(10,20,N_train_constraint).to(device)
            x = x.unsqueeze(1)
            t = t.unsqueeze(1)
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
            if i > 2:
                x_line = torch.linspace(0, 5, N_train_constraint).to(device)
                t_line = torch.linspace(10, 20, 100).to(device)
                X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
                solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
                scipy.io.savemat(py_path + '\\data\\All_pre_t_(' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) + ').mat',
                        {'x': x_line.cpu().numpy(),
                        't': t_line.cpu().numpy(),
                        'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
            return
        elif big_windows_tag == False:
            x = torch.linspace(0,5,N_train_constraint)
            t = torch.linspace((i-2)*(dT/2) + dT,(i-2)*(dT/2) + dT*2,N_train_constraint)
            X, T = torch.meshgrid(x, t)
            X = X.reshape(-1, 1)
            T = T.reshape(-1, 1)
            X = X.to(device, dtype=torch.float32)
            T = T.to(device, dtype=torch.float32)
            real_u3 = analytical_solution(T,X)
            real_u3 = real_u3.cpu().detach().numpy()
            x1 = torch.linspace(0,5,N_train_constraint)
            t1 = torch.linspace(0,10,N_train_constraint)
            X1, T1 = torch.meshgrid(x1, t1)
            X1 = X1.reshape(-1, 1)
            T1 = T1.reshape(-1, 1)
            X1 = X1.to(device, dtype=torch.float32)
            T1 = T1.to(device, dtype=torch.float32)
            uxt3 = model(X1, T1)
            uxt3 = uxt3.cpu().detach().numpy()
            L2_error3 = np.linalg.norm((real_u3 - uxt3).flatten(), 2) / np.linalg.norm(real_u3.flatten(), 2)
            Error3 = np.mean(np.abs(real_u3 - uxt3))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error3) + '绝对误差: %e' % (Error3))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            x = torch.linspace(0,5,N_train_constraint).to(device)
            t = torch.linspace(0,10,N_train_constraint).to(device)
            x = x.unsqueeze(1)
            t = t.unsqueeze(1)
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
            if i == 2:
                x_line = torch.linspace(0, 5, N_train_constraint).to(device)
                t_line = torch.linspace(0, dT, 100).to(device)
                X_grid, T_grid = torch.meshgrid(x_line, t_line, indexing='ij')
                solution_2d = model(X_grid.reshape(-1,1), T_grid.reshape(-1,1))
                scipy.io.savemat(py_path + '\\data\\All_pre_t_(10,20).mat',
                        {'x': x_line.cpu().numpy(),
                        't': t_line.cpu().numpy(),
                        'u': solution_2d.cpu().detach().numpy().reshape(1000, 100)})
            return

# 定义闭包函数
def closure(model: PINN, i: int, lbfgs_optimizer,
            t_train_initial, x_train_initial, u_train_initial,
            t_train_boundary, u_train_boundary_l, u_train_boundary_r,
            t_train_pde, x_train_pde,
            t_train_constraint=None, x_train_constraint=None, u_train_constraint=None,
            t_train_fixation=None, x_train_fixation=None, u_train_fixation=None):
    lbfgs_optimizer.zero_grad()
    x_train_pde.requires_grad_()
    t_train_pde.requires_grad_()
    loss_pde = pde_loss(model, x_train_pde, t_train_pde)
    loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
    loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
    total_loss = loss_pde + loss_initial + loss_boundary
    if i != 0:
        if x_train_constraint is not None and t_train_constraint is not None and u_train_constraint is not None:
            loss_constraint = prev_loss(model, x_train_constraint, t_train_constraint, u_train_constraint)
            total_loss += loss_constraint
        if x_train_fixation is not None and t_train_fixation is not None and u_train_fixation is not None:
            loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
            total_loss += loss_fixation
    total_loss.backward()
    return total_loss

# 定义训练函数
def train_tactic(i: int):
    partial_losses = []
    partial_loss_pde = []
    partial_loss_ic = []
    partial_loss_bc = []
    partial_loss_rd = []
    partial_loss_fp = []
    partial_gradient = []
    model = PINN().to(device)
    if i%2 == 1:
        state = torch.load(os.path.join(py_path, 'model', f'model_({int(((i-3)*(dT/2) + dT))},{int(((i-3)*(dT/2) + dT*2))}).pth'), map_location=device)
        model.load_state_dict(state)
    model.train()
    adam_optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100, history_size=100, line_search_fn='strong_wolfe')
    if i == 0:
        # 初始条件数据生成
        t_train_initial = torch.zeros((N_train_initial,1),device=device)
        x_train_initial = 5 * torch.rand(N_train_initial, 1, device=device)
        u_train_initial=(c / 2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * x_train_initial - a)) ** 2
        # 边界条件数据生成
        t_train_boundary = (dT * torch.rand(N_train_boundary, 1)).to(device)
        x_train_boundary_l = torch.zeros((N_train_boundary,1),device=device)
        x_train_boundary_r = 5 * torch.ones((N_train_boundary,1),device=device)
        u_train_boundary_l = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 0 - 1 / 10 * c * t_train_boundary - a)) ** 2
        u_train_boundary_r = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 5 - 1 / 10 * c * t_train_boundary - a)) ** 2
        # PDE数据生成
        t_train_pde = (dT * torch.rand(N_train_pde, 1)).to(device)
        x_train_pde = (5 * torch.rand(N_train_pde, 1)).to(device)
        t_train_pde.requires_grad_()
        x_train_pde.requires_grad_()
        print("开始训练窗口1")
        for adam_epoch in range(adam_epochs[i]):
            adam_optimizer.zero_grad()
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            loss_total = loss_pde + loss_initial + loss_boundary
            loss_total.backward()
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            loss_history.append(loss_total.item())
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm)
            adam_optimizer.step()
            if adam_epoch % 2000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'boundary_loss': loss_boundary.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epoch
                })
                log_msg = (f"    Adam 窗口[0,10] Epoch {adam_epoch:5d} | 总loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | 边界: {loss_boundary.item():.4e} | 初始: {loss_initial.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(lambda: closure(model, i, lbfgs_optimizer, 
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary,u_train_boundary_l, u_train_boundary_r, 
                    t_train_pde, x_train_pde))
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
            loss_total = loss_pde + loss_initial +  loss_boundary
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm)
            if lbfgs_epoch % 1000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epochs[i]+lbfgs_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'boundary_loss': loss_boundary.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epochs[i] + lbfgs_epoch
                })
                log_msg = (f"   lbfgs 窗口[0,10] Epoch {lbfgs_epoch:5d} | 总loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | 边界: {loss_boundary.item():.4e} | 初始: {loss_initial.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,10).pth'))
        verify(model,i,False)
    elif i == 1:
        (x_train_pde, t_train_pde, 
        t_train_initial, x_train_initial, u_train_initial, 
        t_train_boundary, x_train_boundary_r, x_train_boundary_l, 
        t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand, 
        t_train_fixation, x_train_fixation, u_train_fixation) = generate_data(i, big_windows_tag=True)
        u_train_boundary_l = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 0 - 1 / 10 * c * t_train_boundary - a)) ** 2
        u_train_boundary_r = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 5 - 1 / 10 * c * t_train_boundary - a)) ** 2
        print("开始训练窗口2")
        for adam_epoch in range(adam_epochs[i]):
            adam_optimizer.zero_grad()
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r, t_train_boundary)
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
            loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
            loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
            loss_total.backward()
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            loss_history.append(loss_total.item())
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm)
            partial_loss_fp.append(loss_fixation.item())
            partial_loss_rd.append(loss_data.item())
            adam_optimizer.step()
            if adam_epoch % 2000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'boundary_loss': loss_boundary.item(),
                    'range_constraint_loss': loss_data.item(),
                    'fixation_point_loss': loss_fixation.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epoch
                })
                log_msg = (f"    Adam 窗口[0,20] Epoch {adam_epoch:5d} | 总loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | 边界: {loss_boundary.item():.4e} | 初始: {loss_initial.item():.4e} | data loss: {loss_data.item():.4e} | fixed point: {loss_fixation.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(lambda: closure(
                model, i, lbfgs_optimizer,
                t_train_initial, x_train_initial, u_train_initial, 
                t_train_boundary, u_train_boundary_l, u_train_boundary_r,
                t_train_pde, x_train_pde, 
                t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand,
                t_train_fixation, x_train_fixation, u_train_fixation))
            loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
            loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
            loss_pde = pde_loss(model, x_train_pde, t_train_pde)
            loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
            loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
            loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            loss_history.append(loss_total.item())
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_loss_bc.append(loss_boundary.item())
            partial_gradient.append(grad_norm)
            partial_loss_rd.append(loss_data.item())
            partial_loss_fp.append(loss_fixation.item())
            if lbfgs_epoch % 1000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epochs[i]+lbfgs_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'boundary_loss': loss_boundary.item(),
                    'range_constraint_loss': loss_data.item(),
                    'fixation_point_loss': loss_fixation.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epochs[i] + lbfgs_epoch
                })
                log_msg = (
                    f"   lbfgs 窗口[0,20] Epoch {lbfgs_epoch:5d} | "
                    f"总loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"边界: {loss_boundary.item():.4e} | "
                    f"初始: {loss_initial.item():.4e} | "
                    f"约束: {loss_data.item():.4e} | "
                    f"固定: {loss_fixation.item():.4e}"
                )
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,20).pth'))
        scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
            'total_losses': np.array(partial_losses),
            'pde_losses': np.array(partial_loss_pde),
            'initial_losses': np.array(partial_loss_ic),
            'boundary_losses': np.array(partial_loss_bc),
            'range_constraint_losses': np.array(partial_loss_rd),
            'fixation_point_losses': np.array(partial_loss_fp),
            'gradient_norms': np.array(partial_gradient)
        })
        verify(model, i, True)
    else:
        if i % 2 == 0:
            (x_train_pde, t_train_pde,
            t_train_initial, x_train_initial, u_train_initial, 
            t_train_boundary, x_train_boundary_r, x_train_boundary_l,
            x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
            x_train_fixation, t_train_fixation, u_train_fixation) = generate_data(i, big_windows_tag=False)
            u_train_boundary_l = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 0 - 1 / 10 * c * (t_train_boundary + int(((i-2)*(dT/2) + dT))) - a)) ** 2
            u_train_boundary_r = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 5 - 1 / 10 * c * (t_train_boundary + int(((i-2)*(dT/2) + dT))) - a)) ** 2
            print(f"开始训练窗口{i+1}")
            for adam_epoch in range(adam_epochs[i]):
                adam_optimizer.zero_grad()
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
                loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
                loss_total.backward()
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                adam_optimizer.step()
                if adam_epoch % 2000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'boundary_loss': loss_boundary.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epoch
                    })
                    log_msg = (
                        f"    Adam 窗口[{int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}] Epoch {adam_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
                    with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"Epoch {adam_epoch}, GradNorm {grad_norm:.4e}\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(
                    model, i, lbfgs_optimizer,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, u_train_boundary_l,u_train_boundary_r,
                    t_train_pde, x_train_pde, 
                    t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand,
                    t_train_fixation, x_train_fixation, u_train_fixation))
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
                loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                if lbfgs_epoch % 1000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epochs[i]+lbfgs_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'boundary_loss': loss_boundary.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epochs[i] + lbfgs_epoch
                    })
                    log_msg = (
                        f"   lbfgs 窗口[{int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}] Epoch {lbfgs_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(((i-2)*(dT/2) + dT))},{int(((i-2)*(dT/2) + dT*2))}).pth'))
            scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
                'total_losses': np.array(partial_losses),
                'pde_losses': np.array(partial_loss_pde),
                'initial_losses': np.array(partial_loss_ic),
                'boundary_losses': np.array(partial_loss_bc),
                'range_constraint_losses': np.array(partial_loss_rd),
                'fixation_point_losses': np.array(partial_loss_fp),
                'gradient_norms': np.array(partial_gradient)
            })
            verify(model, i, False)
        elif i % 2 == 1:
            (x_train_pde, t_train_pde,
            t_train_initial, x_train_initial, u_train_initial, 
            t_train_boundary, x_train_boundary_r, x_train_boundary_l,
            x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand,
            x_train_fixation, t_train_fixation, u_train_fixation) = generate_data(i, big_windows_tag=True)
            u_train_boundary_l = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 0 - 1 / 10 * c * (t_train_boundary + int(((i-1)*(dT/2)))) - a)) ** 2
            u_train_boundary_r = (c/2) * sech((torch.sqrt(torch.tensor(c)) / 2) * (5 * 5 - 1 / 10 * c * (t_train_boundary + int(((i-1)*(dT/2)))) - a)) ** 2
            print(f"开始训练窗口{i+1}")
            for adam_epoch in range(adam_epochs[i]):
                adam_optimizer.zero_grad()
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
                loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
                loss_total.backward()
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                adam_optimizer.step()
                if adam_epoch % 2000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'boundary_loss': loss_boundary.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epoch
                    })
                    log_msg = (
                        f"    Adam 窗口[{int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}] Epoch {adam_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
                    with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"Epoch {adam_epoch}, GradNorm {grad_norm:.4e}\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(
                    model, i, lbfgs_optimizer,
                    t_train_initial, x_train_initial, u_train_initial, 
                    t_train_boundary, u_train_boundary_l, u_train_boundary_r,
                    t_train_pde, x_train_pde, 
                    t_train_constraint_rand, x_train_constraint_rand, u_train_constraint_rand,
                    t_train_fixation, x_train_fixation, u_train_fixation))
                loss_initial = init_loss(model, x_train_initial, t_train_initial, u_train_initial)
                loss_boundary = bc_loss(model,u_train_boundary_l,u_train_boundary_r,t_train_boundary)
                loss_pde = pde_loss(model, x_train_pde, t_train_pde)
                loss_data = prev_loss(model, x_train_constraint_rand, t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model, x_train_fixation, t_train_fixation, u_train_fixation)
                loss_total = loss_pde + loss_initial + loss_boundary + loss_data + loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
                partial_loss_bc.append(loss_boundary.item())
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                if lbfgs_epoch % 1000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epochs[i]+lbfgs_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'boundary_loss': loss_boundary.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epochs[i] + lbfgs_epoch
                    })
                    log_msg = (
                        f"   lbfgs 窗口[{int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}] Epoch {lbfgs_epoch:5d} | "
                        f"总loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"边界: {loss_boundary.item():.4e} | "
                        f"初始: {loss_initial.item():.4e} | "
                        f"约束: {loss_data.item():.4e} | "
                        f"固定: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}).pth'))
            scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
                'total_losses': np.array(partial_losses),
                'pde_losses': np.array(partial_loss_pde),
                'initial_losses': np.array(partial_loss_ic),
                'boundary_losses': np.array(partial_loss_bc),
                'range_constraint_losses': np.array(partial_loss_rd),
                'fixation_point_losses': np.array(partial_loss_fp),
                'gradient_norms': np.array(partial_gradient)
            })
            verify(model, i, True)


def main():
    start_time = time.time()
    os.makedirs(py_path + '\\data', exist_ok=True)
    os.makedirs(py_path + '\\model', exist_ok=True)
    os.makedirs(py_path + '\\images', exist_ok=True)
    os.makedirs(py_path + '\\landscape', exist_ok=True)
    os.makedirs(py_path + '\\plot_loss_data', exist_ok=True)
    os.makedirs(py_path + '\\verify_data', exist_ok=True)
    for i in range(2*(N-1)):
        train_tactic(i)
    total_time = (time.time() - start_time) / 3600
    log_msg = f'===== 训练完成=====\n总训练时间: {total_time} 个小时'
    print(log_msg)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_msg)

if __name__ == "__main__":
    loss_history = []
    gradient_history = []
    main()