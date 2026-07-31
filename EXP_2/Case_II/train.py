import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import time
import warnings
import scipy
import csv
from soap import SOAP
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
warnings.filterwarnings("ignore")
py_path = os.path.dirname(os.path.abspath(__file__))
# 定义保存日志的文件路径
log_dir = py_path + '\logs'
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "train_log_soap.txt")
# 梯度记录日志
gradnorm_log_file = os.path.join(log_dir, "gradnorm_log_soap.txt")
with open(log_file, "w", encoding="utf-8") as f:
    f.write("训练日志开始\n")
torch.manual_seed(1234)
np.random.seed(1234)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
N_train_initial = 1000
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
T = 100
dT = 10
N = int(T / dT)

# 定义PINN模型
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
# 解析解
def analytical_solution(t):
    return 0.1 * t + torch.sin(t)

# PDE残差损失计算
def pde_loss(model: PINN,i,t_pde):
    u_pde = model(t_pde)
    u_t = torch.autograd.grad(u_pde.sum(), t_pde, create_graph=True)[0]
    residual = u_t - 0.1 - torch.cos(t_pde + (i//2) * dT)
    loss_pde = torch.mean(residual**2)
    return loss_pde

# 初始条件损失计算
def init_loss(model: PINN, t_ic, u_ic):
    u_pred = model(t_ic)
    if isinstance(u_ic, (int, float)) and u_ic == 0:
        loss_init = torch.mean((u_pred - 0) ** 2)
    else:
        loss_init = torch.mean((u_pred - u_ic) ** 2)
    return loss_init

# 历史解约束损失计算
def prev_loss(model: PINN,t_prev,u_prev):
    u_prev_pred = model(t_prev)
    loss_prev = torch.mean((u_prev_pred - u_prev) ** 2)
    return loss_prev

# 数据生成函数
def generate_data(i: int, big_windows_tag: bool):
    if i == 1:
        # 第二个窗口[0,20]
        t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
        t_train_pde.requires_grad = True
        t_train_initial = torch.zeros_like(t_train_pde).to(device)
        u_train_initial = 0
        data_rand = scipy.io.loadmat(py_path + '\\data\\Minwindows_pre_data_t_(0,10).mat')
        t_train_constraint_rand = torch.tensor(data_rand['t'], dtype=torch.float32, device=device)
        u_train_constraint_rand = torch.tensor(data_rand['u'], dtype=torch.float32, device=device)
        data_fixation = scipy.io.loadmat(py_path + '\\data\\Minwindows_fixation_t_10.mat')
        t_train_fixation = torch.tensor(data_fixation['t'], dtype=torch.float32, device=device)
        u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
        
        return (t_train_pde,
                t_train_initial, u_train_initial,
                t_train_constraint_rand, u_train_constraint_rand,
                t_train_fixation, u_train_fixation)
    else:
        if big_windows_tag==False:
            '''除了[0,10]以外的小窗口'''
            data_fp = scipy.io.loadmat(py_path + '\\data\\Maxwindows_initial_t_' + str(int(i*dT/2)) + '.mat')
            t_train_initial = torch.tensor(data_fp['t'] - 10, dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device) 
            t_train_pde = (dT * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde.requires_grad = True
            data_rand = scipy.io.loadmat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int(i*dT/2)) + ',' + str(int((i+2)*dT/2)) + ').mat')
            u_train_constraint_rand = torch.from_numpy(data_rand['u']).to(device, dtype=torch.float32)
            t_agent = torch.linspace(0,dT,N_train_constraint).to(device).cpu().detach().numpy().reshape(-1, 1)
            t_train_constraint_rand = torch.from_numpy(t_agent).to(device, dtype=torch.float32)
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i+2)*dT/2)) + '.mat')
            t_train_fixation = torch.tensor(data_fixation['t'] - 10, dtype=torch.float32, device=device)
            t_train_fixation = t_train_fixation.requires_grad_(True)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            return (t_train_pde,
                    t_train_initial, u_train_initial,
                    t_train_constraint_rand, u_train_constraint_rand,
                    t_train_fixation,u_train_fixation)
        else:
            '''除了[0,20]以外的大窗口'''
            data_fp = scipy.io.loadmat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i-1)*(dT/2))) + '.mat')
            t_train_initial = torch.tensor(data_fp['t']-10, dtype=torch.float32, device=device)
            u_train_initial = torch.tensor(data_fp['u'], dtype=torch.float32, device=device)
            t_train_pde = (2 * dT * torch.rand(N_train_pde, 1)).to(device)
            t_train_pde.requires_grad_()
            data_rand = scipy.io.loadmat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i-1)*(dT/2))) + ',' + str(int((i+1)*(dT/2))) + ').mat')
            t_agent = torch.linspace(0,dT,N_train_constraint).to(device).cpu().detach().numpy().reshape(-1, 1)
            t_train_constraint_rand = torch.from_numpy(t_agent).to(device, dtype=torch.float32)
            u_train_constraint_rand = torch.from_numpy(data_rand['u']).to(device, dtype=torch.float32)
            data_fixation = scipy.io.loadmat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i+1)*(dT/2))) + '.mat')
            t_train_fixation = torch.tensor(data_fixation['t']-10, dtype=torch.float32, device=device)
            u_train_fixation = torch.tensor(data_fixation['u'], dtype=torch.float32, device=device)
            
            return (t_train_pde,
                    t_train_initial, u_train_initial,
                    t_train_constraint_rand, u_train_constraint_rand,
                    t_train_fixation, u_train_fixation)

# 定义模型验证函数
def verify(model, i, big_windows_tag):
    model.eval()
    if i == 0:
        t = torch.linspace(0,dT,N_train_constraint).to(device)
        real_u = analytical_solution(t)
        uxt = model(t.unsqueeze(1))
        real_u_np = real_u.cpu().detach().numpy().flatten()
        uxt_np = uxt.cpu().detach().numpy().flatten()
        L2_error = np.linalg.norm(real_u_np - uxt_np, 2) / np.linalg.norm(real_u_np, 2)
        Error = np.mean(np.abs(real_u_np - uxt_np))
        log_msg = f'窗口1：区间[0,10]  相对误差: {L2_error:.4e}  绝对误差: {Error:.4e}'
        print(log_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
        t = torch.linspace(0,dT,N_train_constraint).to(device)
        t = t.unsqueeze(1)
        solution = model(t)
        scipy.io.savemat(py_path + '\\data\\Minwindows_pre_data_t_(0,10).mat', 
                        {'t': t.cpu().detach().numpy().reshape(-1, 1),
                        'u': solution.cpu().detach().numpy().reshape(-1, 1)})
        t_fp = torch.ones_like(t)*10
        u_fp = model(t_fp)
        scipy.io.savemat(py_path + '\\data\\Minwindows_fixation_t_10.mat', 
                        {'t': t_fp.cpu().detach().numpy().reshape(-1, 1),
                        'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
        t_line = torch.linspace(0, 10, 1000).to(device)
        t_line = t_line.unsqueeze(1)
        s_line = model(t_line)
        scipy.io.savemat(py_path + '\\data\\All_pre_t_(0,10).mat',
            {'t': t_line.cpu().detach().numpy().reshape(-1, 1),
            'u': s_line.cpu().detach().numpy().reshape(-1, 1)})
        return
    elif i == 1:
        t = torch.linspace(0, 2 * dT,N_train_constraint).to(device)
        real_u = analytical_solution(t)
        uxt = model(t.unsqueeze(1))
        real_u_np = real_u.cpu().detach().numpy().flatten()
        uxt_np = uxt.cpu().detach().numpy().flatten()
        L2_error = np.linalg.norm(real_u_np - uxt_np,2) / np.linalg.norm(real_u_np,2)
        Error = np.mean(np.abs(real_u_np - uxt_np))
        log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2))) + ',' + str(int((i-1)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error) + '绝对误差: %e' % (Error))
        print(log_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
        t1 = torch.linspace(int((i-1)*(dT/2)+dT),int((i-1)*(dT/2) +dT*2), N_train_constraint).to(device)
        real_u1 = analytical_solution(t1)
        uxt1 = model(t1.unsqueeze(1))
        real_u1_np = real_u1.cpu().detach().numpy().flatten()
        uxt1_np = uxt1.cpu().detach().numpy().flatten()
        L2_error1 = np.linalg.norm(real_u1_np - uxt1_np, 2) / np.linalg.norm(real_u1_np, 2)
        Error1 = np.mean(np.abs(real_u1_np - uxt1_np))
        log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error1) + '绝对误差: %e' % (Error1))
        print(log_msg)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_msg + "\n")
        t = torch.linspace(10,20, N_train_constraint).to(device)
        t = t.unsqueeze(1)
        solution = model(t)
        scipy.io.savemat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) + ').mat',
                        {'t': t.cpu().detach().numpy().reshape(-1, 1),
                        'u': solution.cpu().detach().numpy().reshape(-1, 1)})
        t_fp = torch.ones_like(t) * 20
        u_fp = model(t_fp)
        scipy.io.savemat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i-1)*(dT/2) + dT*2)) + '.mat',
                        {'t': t_fp.cpu().detach().numpy().reshape(-1, 1),
                        'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
        t_0 = torch.ones_like(t) * 10
        u_0 = model(t_0)
        scipy.io.savemat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i-1)*(dT/2) + dT)) + '.mat',
                        {'t': t_0.cpu().detach().numpy().reshape(-1, 1),
                        'u': u_0.cpu().detach().numpy().reshape(-1, 1)})
        t_line = torch.linspace(10, 20, 1000).to(device)
        t_line = t_line.unsqueeze(1)
        s_line = model(t_line)
        scipy.io.savemat(py_path + '\\data\\All_pre_t_(10,20).mat',
            {'t': t_line.cpu().detach().numpy().reshape(-1, 1),
            'u': s_line.cpu().detach().numpy().reshape(-1, 1)})
    else:
        if big_windows_tag == True:
            t = torch.linspace(int((i-1)*(dT/2)),int((i+3)*(dT/2)), N_train_constraint).to(device)
            real_u = analytical_solution(t)
            real_u_np = real_u.cpu().detach().numpy().flatten()
            t1 = torch.linspace(0,2 * dT,N_train_constraint).to(device)
            uxt = model(t1.unsqueeze(1))
            uxt_np = uxt.cpu().detach().numpy().flatten()
            L2_error = np.linalg.norm(real_u_np - uxt_np,2) / np.linalg.norm(real_u_np,2)
            Error = np.mean(np.abs(real_u_np - uxt_np))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2))) + ',' + str(int((i+3)*(dT/2))) +']  相对误差: %e' % (L2_error) + '绝对误差: %e' % (Error))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            # 大窗口的后半，实质是完整模型在该后半窗口的真实解
            t1 = torch.linspace((i+1)*(dT/2), (i+3)*(dT/2), N_train_constraint).to(device)
            real_u1 = analytical_solution(t1)
            real_u1_np = real_u1.cpu().detach().numpy().flatten()
            # 预测
            t2 = torch.linspace(10,20,N_train_constraint).to(device)
            uxt2 = model(t2.unsqueeze(1))
            uxt2_np = uxt2.cpu().detach().numpy().flatten()
            L2_error1 = np.linalg.norm(real_u1_np - uxt2_np, 2) / np.linalg.norm(real_u1_np, 2)
            Error1 = np.mean(np.abs(real_u1_np - uxt2_np))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int((i-1)*(dT/2) + dT)) + ',' + str(int((i-1)*(dT/2) + dT*2)) +']  相对误差: %e' % (L2_error1) + '绝对误差: %e' % (Error1))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            t = torch.linspace(10, 20, N_train_constraint).to(device)
            t = t.unsqueeze(1)
            solution = model(t)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_pre_data_t_(' + str(int((i+1)*(dT/2))) + ',' + str(int((i+3)*(dT/2))) + ').mat',
                            {'t': t.cpu().detach().numpy().reshape(-1, 1),
                            'u': solution.cpu().detach().numpy().reshape(-1, 1)})
            t_fp = torch.ones_like(t) * 20
            u_fp = model(t_fp)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_fixation_t_' + str(int((i+3)*(dT/2))) + '.mat',
                            {'t': t_fp.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
            t_0 = torch.ones_like(t) * 10
            u_0 = model(t_0)
            scipy.io.savemat(py_path + '\\data\\Maxwindows_initial_t_' + str(int((i+1)*(dT/2))) + '.mat',
                            {'t': t_0.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_0.cpu().detach().numpy().reshape(-1, 1)})
            t_line = torch.linspace(10, 20, 1000).to(device)
            t_line = t_line.unsqueeze(1)
            s_line = model(t_line)
            scipy.io.savemat(py_path + '\\data\\All_pre_t_(' + str(int((i+1)*(dT/2))) + ',' + str(int((i+3)*(dT/2))) + ').mat',
            {'t': t_line.cpu().detach().numpy().reshape(-1, 1),
            'u': s_line.cpu().detach().numpy().reshape(-1, 1)})
            return
        elif big_windows_tag == False:
            t = torch.linspace(i*(dT/2),(i+2)*(dT/2),N_train_constraint).to(device)
            real_u3 = analytical_solution(t)
            real_u3_np = real_u3.cpu().detach().numpy().flatten()
            t1 = torch.linspace(0,dT,N_train_constraint).to(device)
            uxt3 = model(t1.unsqueeze(1))
            uxt3_np = uxt3.cpu().detach().numpy().flatten()
            L2_error3 = np.linalg.norm(real_u3_np - uxt3_np, 2) / np.linalg.norm(real_u3_np, 2)
            Error3 = np.mean(np.abs(real_u3_np - uxt3_np))
            log_msg =('窗口' + str(i+1) + '：区间[' + str(int(i*(dT/2))) + ',' + str(int((i+2)*(dT/2))) +']  相对误差: %e' % (L2_error3) + '绝对误差: %e' % (Error3))
            print(log_msg)
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(log_msg + "\n")
            t = torch.linspace(0,10, N_train_constraint).to(device)
            t = t.unsqueeze(1)
            solution = model(t)
            scipy.io.savemat(py_path + '\\data\\Minwindows_pre_data_t_(' + str(int((i-2)*(dT/2) + dT)) + ',' + str(int((i-2)*(dT/2) + dT*2)) + ').mat',
                            {'t': t.cpu().detach().numpy().reshape(-1, 1),
                            'u': solution.cpu().detach().numpy().reshape(-1, 1)})
            t_fp = torch.ones_like(t) * 10
            u_fp = model(t_fp)
            scipy.io.savemat(py_path + '\\data\\Minwindows_fixation_t_' + str(int((i-2)*(dT/2) + dT*2)) + '.mat',
                            {'t': t_fp.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_fp.cpu().detach().numpy().reshape(-1, 1)})
            t_0 = torch.ones_like(t) * 0
            u_0 = model(t_0)
            scipy.io.savemat(py_path + '\\data\\Minwindows_initial_t_' + str(int((i-2)*(dT/2) + dT)) + '.mat',
                            {'t': t_0.cpu().detach().numpy().reshape(-1, 1),
                            'u': u_0.cpu().detach().numpy().reshape(-1, 1)})
            return


# 定义闭包函数
def closure(model: PINN, i: int, lbfgs_optimizer,
            t_train_pde,
            t_train_initial,u_train_initial,
            t_train_constraint=None,u_train_constraint=None,
            t_train_fixation=None,u_train_fixation=None,
            w_pde=1.0, w_ic=1.0, w_rd=1.0, w_fp=1.0):
    lbfgs_optimizer.zero_grad()
    t_train_pde.requires_grad_()
    loss_pde = pde_loss(model,i,t_train_pde)
    loss_initial = init_loss(model,t_train_initial,u_train_initial)
    total_loss = w_pde * loss_pde + w_ic * loss_initial
    if i != 0:
        if t_train_constraint is not None and u_train_constraint is not None:
            loss_constraint = prev_loss(model,t_train_constraint,u_train_constraint)
            total_loss += w_rd * loss_constraint
        if t_train_fixation is not None and u_train_fixation is not None:
            loss_fixation = prev_loss(model,t_train_fixation,u_train_fixation)
            total_loss += w_fp * loss_fixation
    total_loss.backward()
    return total_loss

# 定义训练函数
def train_tactic(i: int):
    partial_losses = []
    partial_loss_pde = []
    partial_loss_ic = []
    partial_loss_rd = []
    partial_loss_fp = []
    partial_gradient = []
    model = PINN().to(device)
    if i%2 == 1:
        state = torch.load(os.path.join(py_path, 'model', f'model_({int(dT/2 * (i-1))},{int(dT/2 * (i+1))}).pth'),map_location=device)
        model.load_state_dict(state)
    model.train()
    adam_optimizer = SOAP(model.parameters(),lr = 0.001)
    # adam_optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    lbfgs_optimizer = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=100, history_size=100, line_search_fn='strong_wolfe')
    w_pde = 1
    w_ic = 1
    w_rd = 1 if i != 0 else 0.0
    w_fp = 1 if i != 0 else 0.0
    if i == 0:
        # PDE数据生成
        t_train_pde = (dT * torch.rand(N_train_pde,1)).to(device)
        t_train_pde.requires_grad = True
        # 初始条件数据生成
        t_train_initial = (torch.zeros_like(t_train_pde)).to(device)
        u_train_initial = 0
        print("开始训练窗口1")
        for adam_epoch in range(adam_epochs[i]):
            adam_optimizer.zero_grad()
            loss_initial = init_loss(model,t_train_initial,u_train_initial)
            loss_pde = pde_loss(model,i,t_train_pde)
            loss_total = w_pde * loss_pde + w_ic * loss_initial
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            loss_history.append(loss_total.item())
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_gradient.append(grad_norm)
            loss_total.backward()
            adam_optimizer.step()
            if adam_epoch % 1000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epoch
                })
                log_msg = (f"    Soap [0,10] Epoch {adam_epoch:5d} |  Total loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_initial.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(lambda: closure(model,i,lbfgs_optimizer,t_train_pde,
                                                t_train_initial,u_train_initial,
                                                w_pde=w_pde,w_ic=w_ic,w_rd=w_rd,w_fp=w_fp))
            loss_initial = init_loss(model,t_train_initial,u_train_initial)
            loss_pde = pde_loss(model,i,t_train_pde)
            loss_total = w_pde * loss_pde + w_ic * loss_initial
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
            partial_gradient.append(grad_norm)
            if lbfgs_epoch % 1000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epochs[i]+lbfgs_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epochs[i] + lbfgs_epoch
                })
                log_msg = (f"   lbfgs [0,10] Epoch {lbfgs_epoch:5d} | Total loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_initial.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,10).pth'))
        verify(model,i,False)
    elif i == 1:
        (t_train_pde, 
        t_train_initial, u_train_initial,
        t_train_constraint_rand,u_train_constraint_rand, 
        t_train_fixation,u_train_fixation) = generate_data(i, big_windows_tag=True)
        print("开始训练窗口2")
        for adam_epoch in range(adam_epochs[i]):
            adam_optimizer.zero_grad()
            loss_initial = init_loss(model,t_train_initial,u_train_initial)
            loss_pde = pde_loss(model,i,t_train_pde)
            loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
            loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
            loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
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
            partial_gradient.append(grad_norm)
            partial_loss_fp.append(loss_fixation.item())
            partial_loss_rd.append(loss_data.item())
            adam_optimizer.step()
            if adam_epoch % 1000 == 0:
                plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                os.makedirs(plot_loss_data_dir, exist_ok=True)
                scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                    'total_loss': loss_total.item(),
                    'pde_loss': loss_pde.item(),
                    'initial_loss': loss_initial.item(),
                    'range_constraint_loss': loss_data.item(),
                    'fixation_point_loss': loss_fixation.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epoch
                })
                log_msg = (f"    Soap [0,20] Epoch {adam_epoch:5d} |  Total loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_initial.item():.4e} | data loss: {loss_data.item():.4e} | fp loss: {loss_fixation.item():.4e}")
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
                with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"windows{i+1}, GradNorm {grad_norm:.4e}\n")
        for lbfgs_epoch in range(lbfgs_epochs[i]):
            lbfgs_optimizer.step(lambda: closure(
                model, i, lbfgs_optimizer,
                t_train_pde,
                t_train_initial,u_train_initial,
                t_train_constraint_rand,u_train_constraint_rand,
                t_train_fixation,u_train_fixation,
                w_pde=w_pde, w_ic=w_ic, w_rd=w_rd, w_fp=w_fp))
            loss_initial = init_loss(model,t_train_initial,u_train_initial)
            loss_pde = pde_loss(model,i,t_train_pde)
            loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
            loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
            loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
            grad_norm = 0
            for param in model.parameters():
                if param.grad is not None:
                    grad_norm += param.grad.data.norm(2).item()
            gradient_history.append(grad_norm)
            loss_history.append(loss_total.item())
            partial_losses.append(loss_total.item())
            partial_loss_pde.append(loss_pde.item())
            partial_loss_ic.append(loss_initial.item())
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
                    'range_constraint_loss': loss_data.item(),
                    'fixation_point_loss': loss_fixation.item(),
                    'grad_norm': grad_norm,
                    'epoch': adam_epochs[i] + lbfgs_epoch
                })
                log_msg = (
                    f"   lbfgs [0,20] Epoch {lbfgs_epoch:5d} | "
                    f"Total loss: {loss_total.item():.4e} | "
                    f"PDE: {loss_pde.item():.4e} | "
                    f"IC: {loss_initial.item():.4e} | "
                    f"data loss: {loss_data.item():.4e} | "
                    f"fp loss: {loss_fixation.item():.4e}"
                )
                print(log_msg)
                with open(log_file, "a", encoding="utf-8") as f:
                    f.write(log_msg + "\n")
        torch.save(model.state_dict(), os.path.join(py_path, 'model', 'model_(0,20).pth'))
        scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
            'total_losses': np.array(partial_losses),
            'pde_losses': np.array(partial_loss_pde),
            'initial_losses': np.array(partial_loss_ic),
            'range_constraint_losses': np.array(partial_loss_rd),
            'fixation_point_losses': np.array(partial_loss_fp),
            'gradient_norms': np.array(partial_gradient)
        })
        verify(model,i,True)
    else:
        if i % 2 == 0:
            (t_train_pde,
            t_train_initial, u_train_initial,
            t_train_constraint_rand,u_train_constraint_rand, 
            t_train_fixation,u_train_fixation) = generate_data(i, big_windows_tag=False)
            print(f"开始训练窗口{i+1}")
            for adam_epoch in range(adam_epochs[i]):
                adam_optimizer.zero_grad()
                loss_initial = init_loss(model,t_train_initial, u_train_initial)
                loss_pde = pde_loss(model,i,t_train_pde)
                loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
                loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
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
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                adam_optimizer.step()
                if adam_epoch % 1000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epoch
                    })
                    log_msg = (f"    Soap [{int((i*(dT/2)))},{int(((i+2)*(dT/2)))}] Epoch {adam_epoch:5d} |  Total loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_initial.item():.4e} | data loss: {loss_data.item():.4e} | fp loss: {loss_fixation.item():.4e}")
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
                    with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"Epoch {adam_epoch}, GradNorm {grad_norm:.4e}\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(model, i, lbfgs_optimizer,t_train_pde,
                                    t_train_initial,u_train_initial,
                                    t_train_constraint_rand,u_train_constraint_rand,
                                    t_train_fixation,u_train_fixation,
                                    w_pde=w_pde, w_ic=w_ic, w_rd=w_rd, w_fp=w_fp))
                loss_initial = init_loss(model,t_train_initial,u_train_initial)
                loss_pde = pde_loss(model,i,t_train_pde)
                loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
                loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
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
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epochs[i] + lbfgs_epoch
                    })
                    log_msg = (
                        f"   lbfgs [{int((i*(dT/2)))},{int(((i+2)*(dT/2)))}] Epoch {lbfgs_epoch:5d} | "
                        f"Total loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"IC: {loss_initial.item():.4e} | "
                        f"data loss: {loss_data.item():.4e} | "
                        f"fp loss: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(i*(dT/2))},{int((i+2)*(dT/2))}).pth'))
            scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
                'total_losses': np.array(partial_losses),
                'pde_losses': np.array(partial_loss_pde),
                'initial_losses': np.array(partial_loss_ic),
                'range_constraint_losses': np.array(partial_loss_rd),
                'fixation_point_losses': np.array(partial_loss_fp),
                'gradient_norms': np.array(partial_gradient)
            })
            verify(model, i, False)
        elif i % 2 == 1:
            (t_train_pde, 
            t_train_initial,u_train_initial,
            t_train_constraint_rand,u_train_constraint_rand, 
            t_train_fixation,u_train_fixation) = generate_data(i, big_windows_tag=True)
            print(f"开始训练窗口{i+1}")
            for adam_epoch in range(adam_epochs[i]):
                adam_optimizer.zero_grad()
                loss_initial = init_loss(model,t_train_initial,u_train_initial)
                loss_pde = pde_loss(model,i,t_train_pde)
                loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
                loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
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
                partial_gradient.append(grad_norm)
                partial_loss_rd.append(loss_data.item())
                partial_loss_fp.append(loss_fixation.item())
                adam_optimizer.step()
                if adam_epoch % 1000 == 0:
                    plot_loss_data_dir = os.path.join(py_path, 'plot_loss_data', f'window{i+1}')
                    os.makedirs(plot_loss_data_dir, exist_ok=True)
                    scipy.io.savemat(os.path.join(plot_loss_data_dir, f'loss_data_epoch_{adam_epoch}.mat'), {
                        'total_loss': loss_total.item(),
                        'pde_loss': loss_pde.item(),
                        'initial_loss': loss_initial.item(),
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epoch
                    })
                    log_msg = (f"    Soap [{int(((i-1)*(dT/2)))},{int((i+3)*(dT/2))}] Epoch {adam_epoch:5d} |  Total loss: {loss_total.item():.4e} | PDE: {loss_pde.item():.4e} | IC: {loss_initial.item():.4e} | data loss: {loss_data.item():.4e} | fp loss: {loss_fixation.item():.4e}")
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
                    with open(gradnorm_log_file, "a", encoding="utf-8") as f:
                        f.write(f"Epoch {adam_epoch}, GradNorm {grad_norm:.4e}\n")
            for lbfgs_epoch in range(lbfgs_epochs[i]):
                lbfgs_optimizer.step(lambda: closure(model, i, lbfgs_optimizer,t_train_pde,
                                    t_train_initial,u_train_initial,
                                    t_train_constraint_rand,u_train_constraint_rand,
                                    t_train_fixation,u_train_fixation,
                                    w_pde=w_pde, w_ic=w_ic, w_rd=w_rd, w_fp=w_fp))
                loss_initial = init_loss(model,t_train_initial,u_train_initial)
                loss_pde = pde_loss(model,i,t_train_pde)
                loss_data = prev_loss(model,t_train_constraint_rand, u_train_constraint_rand)
                loss_fixation = prev_loss(model,t_train_fixation, u_train_fixation)
                loss_total = w_pde * loss_pde + w_ic * loss_initial + w_rd * loss_data + w_fp * loss_fixation
                grad_norm = 0
                for param in model.parameters():
                    if param.grad is not None:
                        grad_norm += param.grad.data.norm(2).item()
                gradient_history.append(grad_norm)
                loss_history.append(loss_total.item())
                partial_losses.append(loss_total.item())
                partial_loss_pde.append(loss_pde.item())
                partial_loss_ic.append(loss_initial.item())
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
                        'range_constraint_loss': loss_data.item(),
                        'fixation_point_loss': loss_fixation.item(),
                        'grad_norm': grad_norm,
                        'epoch': adam_epochs[i] + lbfgs_epoch
                    })
                    log_msg = (
                        f"   lbfgs [{int(((i-1)*(dT/2)))},{int((i+3)*(dT/2))}] Epoch {lbfgs_epoch:5d} | "
                        f"Total loss: {loss_total.item():.4e} | "
                        f"PDE: {loss_pde.item():.4e} | "
                        f"IC: {loss_initial.item():.4e} | "
                        f"data loss: {loss_data.item():.4e} | "
                        f"fp loss: {loss_fixation.item():.4e}"
                    )
                    print(log_msg)
                    with open(log_file, "a", encoding="utf-8") as f:
                        f.write(log_msg + "\n")
            torch.save(model.state_dict(), os.path.join(py_path, 'model', f'model_({int(((i-1)*(dT/2)))},{int(((i-1)*(dT/2) + dT*2))}).pth'))
            scipy.io.savemat(os.path.join(py_path, 'plot_loss_data', f'window{i+1}', 'full_loss_data.mat'), {
                'total_losses': np.array(partial_losses),
                'pde_losses': np.array(partial_loss_pde),
                'initial_losses': np.array(partial_loss_ic),
                'range_constraint_losses': np.array(partial_loss_rd),
                'fixation_point_losses': np.array(partial_loss_fp),
                'gradient_norms': np.array(partial_gradient)
            })
            verify(model,i,True)


def main():
    start_time = time.time()
    os.makedirs(py_path + '\\data', exist_ok=True)
    os.makedirs(py_path + '\\model', exist_ok=True)
    os.makedirs(py_path + '\\images', exist_ok=True)
    os.makedirs(py_path + '\\landscape', exist_ok=True)
    os.makedirs(py_path + '\\plot_loss_data', exist_ok=True)
    os.makedirs(py_path + '\\verify_data', exist_ok=True)
    # for i in range(3,2*(N-1)):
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