# HDND - 分组密码深度学习攻击框架

## 项目简介

HDND是一种融合高阶差分密码分析与神经网络的分组密码区分器方案。该项目实现了密码算法的完整实现、差分数据生成、模型训练和密钥恢复等功能。

## 项目结构

```
HDND/
├── HIGHT/                  # HIGHT密码算法相关代码
│   ├── retrained_results/  # 再训练模型结果
│   ├── save_model/         # 保存的模型文件
│   ├── hight.py            # HIGHT算法、高阶差分形式数据样本生成，对应论文5.1节内容
│   ├── hight_gohr.py       # HIGHT算法、单经典差分形式数据样本生成
│   ├── model.py            # 神经网络模型定义
│   ├── model_gohr.py       # Gohr神经网络模型定义
│   ├── model_train.py      # 模型训练，对应论文5.2节内容
│   ├── model_train_gohr.py # Gohr神经网络模型训练
│   └── retrain.py          # 模型再训练，对应论文5.3节内容
├── Speck3264/              # Speck32/64密码算法相关代码
│   ├── attack_results/     # 9轮密钥恢复攻击攻击结果
│   ├── different_amounts_of_data/ # 保存不同数据量的模型
│   ├── save_model/         # 保存的模型文件
│   ├── key_recovery.py     # 密钥恢复攻击，对应论文第4节内容
│   ├── model.py            # 神经网络模型定义
│   ├── model_8_round_train.py # 8轮模型训练
│   ├── model_train.py      # 模型训练，对应论文3.4节内容
│   ├── oneround_test.py    # 单轮测试
│   └── speck.py            # Speck32/64算法、高阶差分形式数据样本生成，对应论文3.2节内容
└── README.md               # 项目说明文档
```

## 密码算法实现

### HIGHT算法

HIGHT是一种轻量级分组密码算法，具有8字节（64位）的分组长度和16字节（128位）的密钥长度。项目实现了：

- 完整的HIGHT加密算法（支持自定义轮次）
- 密钥调度算法
- 差分数据生成器

### Speck32/64算法

Speck是一种轻量级分组密码算法家族，本项目实现了Speck32/64变体，具有2字节（16位）的字长、4字节（32位）的分组长度和8字节（64位）的密钥长度。项目实现了：

- 完整的Speck32/64加解密算法
- 轮密钥扩展
- 差分数据生成器
- 测试向量验证

## 运行环境

- Python 3.12.2
- PyTorch 2.7.1

## 使用方法

### 训练模型

1. 进入相应的密码算法目录（HIGHT或Speck3264）
2. 运行模型训练脚本：

   ```bash
   python model_train.py
   ```
3. 训练完成后，模型会保存到`save_model`目录

   ```
### 密钥恢复

对于Speck32/64算法，可以运行密钥恢复脚本：
```bash
python key_recovery.py
```

## 实验结果

项目包含了不同轮数、不同数据量的模型训练结果，存放在相应的目录中：

- HIGHT/retrained_results/：再训练模型结果
- HIGHT/save_model/：保存的HIGHT模型
- Speck3264/attack_results/：Speck32/64 9轮密钥恢复攻击结果
- Speck3264/different_amounts_of_data/：不同训练集数据量的Speck模型
- Speck3264/save_model/：保存的Speck模型
