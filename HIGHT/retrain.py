import copy
import torch
import torch.nn as nn
import time
import pandas as pd
import numpy as np
import hight_gohr as hg
import torch.utils.data as Data

# ================= 注入噪声 =================
def add_noise_to_model(model, noise_std=1e-4, inplace=False):
    """
    给模型参数添加高斯噪声，用于在好区域附近随机勘探
    """
    if not inplace:
        model = copy.deepcopy(model)
        
    model.eval() 
    
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                # 只对权重加噪声
                noise = torch.randn_like(param) * noise_std
                param.add_(noise)
                
    return model

# ================= 学习率调度 =================
def cyclic_lr(num_epochs, high_lr, low_lr):
    res = lambda i: (low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr)) / high_lr
    return res

# ================= 数据加载 =================
def load_data(num_rounds=9, diff = 0x0000800000000000):
    print("正在生成数据...")
    X, Y = hg.make_train_data(10**7, num_rounds, diff=diff)
    X_eval, Y_eval = hg.make_train_data(10**6, num_rounds, diff=diff)
    
    print("正在转换Tensor...")
    X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, 4, 32)
    Y_tensor = torch.tensor(Y, dtype=torch.float32)
    X_eval_tensor = torch.tensor(X_eval, dtype=torch.float32).reshape(-1, 4, 32)
    Y_eval_tensor = torch.tensor(Y_eval, dtype=torch.float32)

    train_dataset = Data.TensorDataset(X_tensor, Y_tensor)
    val_dataset = Data.TensorDataset(X_eval_tensor, Y_eval_tensor)

    train_dataloader = Data.DataLoader(train_dataset, batch_size=5000, shuffle=True, num_workers=16, pin_memory=True)
    val_dataloader = Data.DataLoader(val_dataset, batch_size=5000, shuffle=True, num_workers=16, pin_memory=True)

    return train_dataloader, val_dataloader

# ================= 核心训练流程 =================
def retrain_model_process(model, train_dataloader, val_dataloader, num_epoches,
                          mode='fixed',          # 学习率'fixed' 或 'cyclic'
                          base_lr=0.0001,        # 微调模式下的固定学习率
                          cycle_length=10, 
                          high_lr=0.002, 
                          low_lr=0.0001,
                          save_path='retrained_model.pth'):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device:{device}')
    
    # 优化器设置
    if mode == 'fixed':
        print(f"[模式] 固定小学习率微调: LR = {base_lr}")
        optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-5)
        scheduler = None # 不使用周期性调度
    else:
        print(f"[模式] 周期性学习率重启")
        optimizer = torch.optim.Adam(model.parameters(), lr=high_lr, weight_decay=1e-5)
        lr_lambda = cyclic_lr(num_epochs=cycle_length, high_lr=high_lr, low_lr=low_lr)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    criterion = nn.BCELoss()
    model = model.to(device)
    
    # 初始化最佳权重为当前加载的第10轮权重
    best_model_wts = copy.deepcopy(model.state_dict())
    # 验证初始的第10轮权重表现
    print("正在验证初始加载的模型性能...")
    model.eval()
    initial_val_corrects = 0
    initial_val_num = 0
    with torch.no_grad():
        for step, (b_x, b_y) in enumerate(val_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            output = model(b_x)
            pre_lab = torch.argmax(output, dim=1)
            true_lab = torch.argmax(b_y, dim=1)
            initial_val_corrects += torch.sum(pre_lab == true_lab).item()
            initial_val_num += b_x.size(0)
    initial_val_acc = initial_val_corrects / initial_val_num
    best_acc = initial_val_acc
    print(f"初始模型 (Epoch 10) 验证集准确率: {initial_val_acc:.4f}")

    train_loss_all = []
    train_acc_all = []
    val_loss_all = []
    val_acc_all = []
    since = time.time()

    for epoch in range(num_epoches):
        print(f"\nEpoch {epoch}/{num_epoches-1}")
        print("-"*10)
        
        if mode == 'cyclic' and scheduler is not None:
            current_lr = optimizer.param_groups[0]['lr']
        else:
            current_lr = base_lr
        print(f"Current Learning Rate: {current_lr:.6f}")
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_corrects = 0
        train_num = 0
        epoch_start = time.time()

        for step, (b_x, b_y) in enumerate(train_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)

            output = model(b_x)
            loss = criterion(output, b_y)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * b_x.size(0)
            pre_lab = torch.argmax(output, dim=1)
            true_lab = torch.argmax(b_y, dim=1)
            train_corrects += torch.sum(pre_lab == true_lab).item()
            train_num += b_x.size(0)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_num = 0
        
        with torch.no_grad():
            for step, (b_x, b_y) in enumerate(val_dataloader):
                b_x = b_x.to(device)
                b_y = b_y.to(device)
                
                output = model(b_x)
                loss = criterion(output, b_y)
                
                val_loss += loss.item() * b_x.size(0)
                pre_lab = torch.argmax(output, dim=1)
                true_lab = torch.argmax(b_y, dim=1)
                val_corrects += torch.sum(pre_lab == true_lab).item()
                val_num += b_x.size(0)

        train_loss = train_loss / train_num
        train_acc = train_corrects / train_num
        val_loss = val_loss / val_num
        val_acc = val_corrects / val_num

        train_loss_all.append(train_loss)
        train_acc_all.append(train_acc)
        val_loss_all.append(val_loss)
        val_acc_all.append(val_acc)

        print(f"train_loss:{train_loss:.4f}  train_acc:{train_acc:.4f}")
        print(f"val_loss:{val_loss:.4f}  val_acc:{val_acc:.4f}")
        print(f"本轮耗时：{time.time()-epoch_start:.2f}s，总耗时：{time.time()-since:.2f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            print(f"[更新] 发现更好的模型: {best_acc:.4f}")
            best_model_wts = copy.deepcopy(model.state_dict())
            # 实时保存最佳
            torch.save(best_model_wts, save_path.replace('.pth', '_best.pth'))
        
        # 如果是 cyclic 模式才更新 scheduler
        if mode == 'cyclic' and scheduler is not None:
            scheduler.step()

    torch.save(best_model_wts, save_path)
    print(f"\n训练结束。最佳验证准确率: {best_acc:.4f}")
    
    train_process = pd.DataFrame(data={
        "epoch": range(num_epoches),
        "train_loss": train_loss_all,
        "train_acc": train_acc_all,
        "val_loss": val_loss_all,
        "val_acc": val_acc_all,
    })
    train_process.to_csv(save_path.replace('.pth', '_process.csv'), index=False)

    return train_process
        
# ================= 主程序入口 =================
if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    
    # 1. 加载数据 
    train_dataloader, val_dataloader = load_data(num_rounds=9, diff = 0x0000800000000000)
    
    # 2. 定义模型结构
    from model_gohr import ResNet
    model = ResNet(n=2)
    
    # 3. 加载第10轮的权重 
    checkpoint_path = 'save_model/gohr_8000_10_round_best_model_01_10.pth' 
    print(f"正在加载模型: {checkpoint_path}")
    
    try:
        model.load_state_dict(torch.load(checkpoint_path))
    except Exception as e:
        print(f"直接加载失败，尝试加载DataParallel包裹的模型或其他格式: {e}")
    
    # ==========================================
    # 选择：是否要加噪声？
    # ==========================================
    
    # 选项 1: 直接微调 (不加噪声，只把学习率调小)
    # perturbed_model = model 
    
    # 选项 2: 随机扰动
    noise_level = 5e-5 
    print(f"正在对模型参数注入高斯噪声 (Std={noise_level})...")
    perturbed_model = add_noise_to_model(model, noise_std=noise_level)
    
    # 4. 开始再训练
    retrain_model_process(
        perturbed_model, 
        train_dataloader, 
        val_dataloader,
        num_epoches=50,           
        mode='fixed',              
        base_lr=1e-5, 
        save_path='retrained_results/10round_retrained_noise.pth' # 保存路径
    )