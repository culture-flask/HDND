import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as Data
from torch.utils.data import IterableDataset
import time
from model import ResNet
import speck as sp

# -------------------------- 全局配置与超参定义 --------------------------
# 设备配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 模型保存路径
SAVE_DIR = './save_model'
os.makedirs(SAVE_DIR, exist_ok=True)
# 差分定义
MAIN_DIFF = (0x0040, 0x0000)       # 主任务输入差分
STAGE1_DIFF = (0x8000, 0x840a)     # 阶段1微调的5轮任务差分
# 训练超参数
STAGE1_EPOCH = 10
STAGE1_BATCH = 5000
STAGE1_LR = 1e-4
STAGE1_SAMPLES = 10**7

STAGE2_BATCH = 10000
STAGE2_LR = 1e-4
STAGE2_SAMPLES = 10**8

STAGE3_LR_LIST = [1e-5, 1e-6]
STAGE3_BATCH = 10000
STAGE3_SAMPLES_PER_STEP = 10**8

# 正则化与优化器参数
WEIGHT_DECAY = 1e-5  # L2正则化系数
ADAM_BETAS = (0.9, 0.999)  # Adam默认参数

# -------------------------- 数据生成 --------------------------
class SpeckIterableDataset(IterableDataset):
    def __init__(self, total_samples, num_rounds, diff, batch_size):
        super().__init__()
        self.total_samples = total_samples
        self.num_rounds = num_rounds
        self.diff = diff
        self.batch_size = batch_size
        # 计算总迭代步数
        self.total_steps = total_samples // batch_size

    def __iter__(self):
        for _ in range(self.total_steps):
            # 每次迭代生成一个batch的数据
            X, Y = sp.make_train_data(self.batch_size, self.num_rounds, diff=self.diff)
            # 转换为Tensor，匹配现有的输入shape (-1, 8, 16)
            X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, 8, 16)
            Y_tensor = torch.tensor(Y, dtype=torch.float32)
            # 逐样本yield，适配DataLoader
            for x, y in zip(X_tensor, Y_tensor):
                yield x, y

def get_dataloader(total_samples, num_rounds, diff, batch_size, shuffle=True, num_workers=8):
    if total_samples <= 1e7:
        X, Y = sp.make_train_data(total_samples, num_rounds, diff=diff)
        X_tensor = torch.tensor(X, dtype=torch.float32).reshape(-1, 8, 16)
        Y_tensor = torch.tensor(Y, dtype=torch.float32)
        dataset = Data.TensorDataset(X_tensor, Y_tensor)
        dataloader = Data.DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=shuffle, 
            num_workers=num_workers,
            pin_memory=True
        )
    else:
        dataset = SpeckIterableDataset(total_samples, num_rounds, diff, batch_size)
        dataloader = Data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True
        )
    return dataloader

# -------------------------- 训练函数 --------------------------
def train_epoch(model, dataloader, criterion, optimizer, epoch, total_epoch):
    """
    单轮训练函数，返回训练loss和准确率
    """
    model.train()
    train_loss = 0.0
    train_corrects = 0
    train_num = 0
    start_time = time.time()

    for step, (b_x, b_y) in enumerate(dataloader):
        b_x = b_x.to(DEVICE)
        b_y = b_y.to(DEVICE)

        # 前向传播
        output = model(b_x)
        loss = criterion(output, b_y)

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计指标
        train_loss += loss.item() * b_x.size(0)
        pre_lab = torch.argmax(output, dim=1)
        true_lab = torch.argmax(b_y, dim=1)
        train_corrects += torch.sum(pre_lab == true_lab).item()
        train_num += b_x.size(0)

        # 打印进度
        if step % 10000 == 0:
            print(f"Epoch [{epoch}/{total_epoch}] | Step [{step}] | Loss: {loss.item():.6f} | Acc: {train_corrects/train_num:.4f}")

    # 计算本轮平均指标
    epoch_loss = train_loss / train_num
    epoch_acc = train_corrects / train_num
    epoch_time = time.time() - start_time
    print(f"===== Epoch [{epoch}/{total_epoch}] 完成 | 训练Loss: {epoch_loss:.6f} | 训练Acc: {epoch_acc:.4f} | 耗时: {epoch_time:.2f}s =====")
    
    return epoch_loss, epoch_acc

def validate_model(model, dataloader, criterion):
    model.eval()
    val_loss = 0.0
    val_corrects = 0
    val_num = 0

    with torch.no_grad():
        for step, (b_x, b_y) in enumerate(dataloader):
            b_x = b_x.to(DEVICE)
            b_y = b_y.to(DEVICE)
            
            output = model(b_x)
            loss = criterion(output, b_y)
            
            val_loss += loss.item() * b_x.size(0)
            pre_lab = torch.argmax(output, dim=1)
            true_lab = torch.argmax(b_y, dim=1)
            val_corrects += torch.sum(pre_lab == true_lab).item()
            val_num += b_x.size(0)

    val_loss = val_loss / val_num
    val_acc = val_corrects / val_num
    print(f"===== 验证完成 | 验证Loss: {val_loss:.6f} | 验证Acc: {val_acc:.4f} =====")
    
    return val_loss, val_acc

# -------------------------- 三阶段训练主流程 --------------------------
def train_8round_distinguisher(pretrained_7round_path):
    """
    8轮神经区分器的三阶段训练流程
    :param pretrained_7round_path: 预训练好的7轮模型路径，例如'save_model/7_round_best_model_06.pth'
    """
    # ========== 初始化模型、损失函数、验证集 ==========
    print("="*80)
    print("开始初始化8轮区分器训练流程，加载7轮预训练模型...")
    print("="*80)

    # 加载预训练好的7轮模型
    model = ResNet(2).to(DEVICE)
    model.load_state_dict(torch.load(pretrained_7round_path, map_location=DEVICE))
    print(f"成功加载7轮预训练模型: {pretrained_7round_path}")

    # 损失函数
    criterion = nn.CrossEntropyLoss()
    # 验证集：10^6样本
    print("生成验证集...")
    val_dataloader = get_dataloader(
        total_samples=10**6, 
        num_rounds=8, 
        diff=MAIN_DIFF, 
        batch_size=5000, 
        num_workers=8
    )

    # 记录训练日志
    train_log = {
        "stage1": {"loss": [], "acc": []},
        "stage2": {"loss": [], "acc": []},
        "stage3": {"loss": [], "acc": []}
    }
    best_val_acc = 0.0

    # ========== 阶段1：7轮模型定向微调 ==========
    print("\n" + "="*80)
    print("【阶段1】7轮模型微调：5轮Speck，差分0x8000/0x840a")
    print("="*80)

    # 生成阶段1的训练集
    stage1_train_dataloader = get_dataloader(
        total_samples=STAGE1_SAMPLES,
        num_rounds=5,
        diff=STAGE1_DIFF,
        batch_size=STAGE1_BATCH,
        num_workers=16
    )

    # 优化器：Adam+L2正则
    optimizer_stage1 = torch.optim.Adam(
        model.parameters(),
        lr=STAGE1_LR,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY
    )

    # 阶段1训练循环
    for epoch in range(1, STAGE1_EPOCH+1):
        train_loss, train_acc = train_epoch(model, stage1_train_dataloader, criterion, optimizer_stage1, epoch, STAGE1_EPOCH)
        train_log["stage1"]["loss"].append(train_loss)
        train_log["stage1"]["acc"].append(train_acc)

    # 保存阶段1的模型
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "8round_stage1_model_4.pth"))
    print("阶段1训练完成，模型已保存至: save_model/8round_stage1_model_04.pth")

    # ========== 阶段2：8轮任务初始化训练 ==========
    print("\n" + "="*80)
    print("【阶段2】8轮任务初始训练：8轮Speck，差分0x0040/0x0000，10^9样本")
    print("="*80)

    # 生成阶段2的训练集
    stage2_train_dataloader = get_dataloader(
        total_samples=STAGE2_SAMPLES,
        num_rounds=8,
        diff=MAIN_DIFF,
        batch_size=STAGE2_BATCH,
        num_workers=16
    )

    # 优化器：固定学习率1e-4
    optimizer_stage2 = torch.optim.Adam(
        model.parameters(),
        lr=STAGE2_LR,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY
    )

    # 阶段2单轮训练
    train_loss, train_acc = train_epoch(model, stage2_train_dataloader, criterion, optimizer_stage2, 1, 1)
    train_log["stage2"]["loss"].append(train_loss)
    train_log["stage2"]["acc"].append(train_acc)

    # 验证并保存最优模型
    val_loss, val_acc = validate_model(model, val_dataloader, criterion)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), os.path.join(SAVE_DIR, "8round_stage2_best_model_04.pth"))
        print(f"阶段2最优模型已保存，验证准确率: {val_acc:.4f}")

    # ========== 阶段3：阶梯式学习率精细化微调 ==========
    print("\n" + "="*80)
    print("【阶段3】阶梯式学习率微调，两次降低学习率至1e-5、1e-6")
    print("="*80)

    for idx, lr in enumerate(STAGE3_LR_LIST):
        print(f"\n--- 微调步骤 {idx+1}/{len(STAGE3_LR_LIST)}，学习率设置为: {lr} ---")
        
        # 生成当前步骤的训练集
        stage3_train_dataloader = get_dataloader(
            total_samples=STAGE3_SAMPLES_PER_STEP,
            num_rounds=8,
            diff=MAIN_DIFF,
            batch_size=STAGE3_BATCH,
            num_workers=16
        )

        # 优化器更新学习率
        optimizer_stage3 = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=ADAM_BETAS,
            weight_decay=WEIGHT_DECAY
        )

        # 单轮训练
        train_loss, train_acc = train_epoch(model, stage3_train_dataloader, criterion, optimizer_stage3, idx+1, len(STAGE3_LR_LIST))
        train_log["stage3"]["loss"].append(train_loss)
        train_log["stage3"]["acc"].append(train_acc)

        # 验证并更新最优模型
        val_loss, val_acc = validate_model(model, val_dataloader, criterion)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "8round_final_best_model_04.pth"))
            print(f"新的最优模型已保存，验证准确率: {val_acc:.4f}")

    # ========== 训练完成 ==========
    print("\n" + "="*80)
    print(f"8轮神经区分器训练全部完成！最优验证准确率: {best_val_acc:.4f}")
    print(f"最终模型保存路径: {os.path.join(SAVE_DIR, '8round_final_best_model_04.pth')}")
    print("="*80)

    return model, train_log

# -------------------------- 测试函数 --------------------------
def test_model_process(model, test_dataloader):
    device = DEVICE
    criterion = nn.CrossEntropyLoss()
    model = model.to(device)

    test_loss = 0.0
    test_corrects = 0
    test_num = 0

    model.eval()
    test_loss = 0.0
    test_corrects = 0
    test_num = 0
    
    with torch.no_grad():
        for step, (b_x, b_y) in enumerate(test_dataloader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            
            output = model(b_x)
            loss = criterion(output, b_y)
            
            test_loss += loss.item() * b_x.size(0)
            pre_lab = torch.argmax(output, dim=1)
            true_lab = torch.argmax(b_y, dim=1)
            test_corrects += torch.sum(pre_lab == true_lab).item()
            test_num += b_x.size(0)

    test_loss = test_loss / test_num
    test_acc = test_corrects / test_num

    print("test_loss:{:.4f}  test_acc:{:.4f}".format(test_loss, test_acc))

    return test_loss, test_acc

# ===================== 主函数入口 ======================
if __name__ == '__main__':
    # ========== 1. 执行8轮区分器完整训练 ==========
    # 预训练好的7轮模型路径
    PRETRAINED_7ROUND_PATH = 'save_model/7_round_best_model_06.pth'
    trained_model, train_log = train_8round_distinguisher(PRETRAINED_7ROUND_PATH)

    # ========== 2. 测试最终训练好的8轮模型 ==========
    print("\n" + "="*80)
    print("开始测试最终8轮神经区分器模型...")
    print("="*80)
    # 生成8轮测试集
    test_dataloader = get_dataloader(
        total_samples=10**6, 
        num_rounds=8, 
        diff=MAIN_DIFF, 
        batch_size=5000, 
        num_workers=16
    )
    # 加载最优模型测试
    final_model = ResNet(2).to(DEVICE)
    final_model.load_state_dict(torch.load(os.path.join(SAVE_DIR, '8round_final_best_model_04.pth'), map_location=DEVICE))
    test_model_process(final_model, test_dataloader)
