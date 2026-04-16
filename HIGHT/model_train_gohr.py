import copy
import torch
import torch.nn as nn
import time
import pandas as pd
import numpy as np
import hight_gohr as hg
import torch.utils.data as Data

def cyclic_lr(num_epochs, high_lr, low_lr):
    res = lambda i: (low_lr + ((num_epochs-1) - i % num_epochs)/(num_epochs-1) * (high_lr - low_lr)) / high_lr
    return res

def load_data(num_rounds=8, diff=0x0000010000000000): 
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

    train_dataloader = Data.DataLoader(train_dataset, batch_size=5000, shuffle=True, num_workers=16,pin_memory=True)
    val_dataloader = Data.DataLoader(val_dataset, batch_size=5000, shuffle=True, num_workers=16,pin_memory=True)

    return train_dataloader, val_dataloader


def train_model_process(model, train_dataloader, val_dataloader, num_epoches,
                        batch_size=5000, cycle_length=10, high_lr=0.002, low_lr=0.0001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'device:{device}')
    
    optimizer = torch.optim.Adam(model.parameters(), lr=high_lr, weight_decay=1e-5)
    criterion = nn.BCELoss()
    
    model = model.to(device)
    best_model_wts = copy.deepcopy(model.state_dict())
    lr_lambda = cyclic_lr(num_epochs=cycle_length, high_lr=high_lr, low_lr=low_lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    
    best_acc = 0.0
    train_loss_all = []
    train_acc_all = []
    val_loss_all = []
    val_acc_all = []
    since = time.time()

    for epoch in range(num_epoches):
        print(f"\nEpoch {epoch}/{num_epoches-1}")
        print("-"*10)
        
        current_lr = optimizer.param_groups[0]['lr']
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
            best_model_wts = copy.deepcopy(model.state_dict())
        
        scheduler.step()

    torch.save(best_model_wts, 'save_model/gohr_8000_9_round_best_model_01.pth')
    
    train_process = pd.DataFrame(data={
        "epoch": range(num_epoches),
        "train_loss": train_loss_all,
        "train_acc": train_acc_all,
        "val_loss": val_loss_all,
        "val_acc": val_acc_all,
    })
    # 保存为 CSV 文件
    train_process.to_csv('save_model/gohr_8000_9_round_train_process_01.csv', index=False)

    return train_process
        

if __name__ == '__main__':
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataloader, val_dataloader = load_data(num_rounds=8, diff = 0x0000800000000000)
    #train_dataloader, val_dataloader = load_data(num_rounds=9, diff = 0x0000010000000000)
    #train_dataloader, val_dataloader = load_data(num_rounds=9, diff = 0x0080000000000000)
    
    from model_gohr import ResNet
    model = ResNet(n=2) 
    
    train_model_process(
        model, 
        train_dataloader, 
        val_dataloader,
        num_epoches=40
    )