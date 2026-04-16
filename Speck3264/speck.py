"""
Speck 分组密码与数据生成工具函数（16-bit word 版本）。

包含：
- 轮函数参数与位运算工具（ROL/ROR）
- 单轮加解密与多轮加解密
- 密钥扩展
- 数据集二进制展开
- 训练/对照数据生成器

"""

import numpy as np
from os import urandom
import random

def WORD_SIZE():
    """字长（比特数）。Speck-32/64 变种中为 16。"""
    return(16);

def ALPHA():
    """左/右旋常量之一。"""
    return(7);

def BETA():
    """左/右旋常量之二。"""
    return(2);

MASK_VAL = 2 ** WORD_SIZE() - 1;
"""掩码：用于截断至 WORD_SIZE 位。"""

def one_hot_encode_binary(y):
    """将一维的二分类标签向量 y 编码为独热矩阵 (N, 2)。

    参数:
      y: 形如 (N,) 的 0/1 向量或可转为该形状的数组

    返回:
      形如 (N, 2) 的 0/1 矩阵，其中第 i 行是 [1,0] 或 [0,1]
    """
    y = np.asarray(y).reshape(-1).astype(np.uint8)
    return np.eye(2, dtype=np.uint8)[y]

def shuffle_together(l):
    """对一组数组以相同随机态进行同步洗牌，保持对应关系。"""
    state = np.random.get_state();
    for x in l:
        np.random.set_state(state);
        np.random.shuffle(x);

def rol(x,k):
    """循环左移（按 WORD_SIZE 截断）。"""
    return(((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k)));

def ror(x,k):
    """循环右移（按 WORD_SIZE 截断）。"""
    return((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL));

def enc_one_round(p, k):
    """Speck 单轮加密。

    参数:
      p: 明文分量二元组 (x, y)
      k: 轮密钥
    返回:
      (c0, c1): 单轮后的新分量
    """
    c0, c1 = p[0], p[1];
    # 按规范：右旋、加法取模、异或、左旋、异或
    c0 = ror(c0, ALPHA());
    c0 = (c0 + c1) & MASK_VAL;
    c0 = c0 ^ k;
    c1 = rol(c1, BETA());
    c1 = c1 ^ c0;
    return(c0,c1);

def dec_one_round(c,k):
    """Speck 单轮解密（enc_one_round 的逆）。"""
    c0, c1 = c[0], c[1];
    c1 = c1 ^ c0;
    c1 = ror(c1, BETA());
    c0 = c0 ^ k;
    c0 = (c0 - c1) & MASK_VAL;
    c0 = rol(c0, ALPHA());
    return(c0, c1);

def expand_key(k, t):
    """密钥扩展：由主密钥 k 生成 t 轮的轮密钥序列。"""
    ks = [0 for i in range(t)];
    ks[0] = k[len(k)-1];
    l = list(reversed(k[:len(k)-1]));
    for i in range(t-1):
        # 轮密钥生成过程
        l[i%3], ks[i+1] = enc_one_round((l[i%3], ks[i]), i);
    return(ks);

def encrypt(p, ks):
    """多轮加密：对分量 (x, y) 依次应用轮密钥序列 ks。"""
    x, y = p[0], p[1];
    for k in ks:
        x,y = enc_one_round((x,y), k);
    return(x, y);

def decrypt(c, ks):
    """多轮解密：逆序应用轮密钥序列。"""
    x, y = c[0], c[1];
    for k in reversed(ks):
        x, y = dec_one_round((x,y), k);
    return(x,y);

#convert_to_binary 接收密文对数组作为输入。
#第一行是第一个密文的左半部分，第二行是右半部分，
#第三行是第二个密文的左半部分，依此类推。
#返回包含相同数据的按位二进制向量数组。
def convert_to_binary(arr):
  """将 [ct0L, ct0R, ct1L, ct1R] 转为按位展开的二进制特征矩阵。

  返回形状：(N, len_arr*WORD_SIZE)
  """
  len_arr = len(arr);
  X = np.zeros((len_arr * WORD_SIZE(),len(arr[0])),dtype=np.uint8);
  for i in range(len_arr * WORD_SIZE()):
    index = i // WORD_SIZE();
    offset = WORD_SIZE() - (i % WORD_SIZE()) - 1;
    X[i] = (arr[index] >> offset) & 1;
  X = X.transpose();
  return(X);

#训练数据生成器
def make_train_data(n, nr, diff):
  """生成训练数据。

  n: 样本数；nr: 轮数；diff: 输入差分(tuple)。
  Y=1: 使用固定差分；Y=0: 使用随机第二明文。
  返回 (X, Y)。"""
  Y = np.frombuffer(urandom(n), dtype=np.uint8); Y = Y & 1;
  keys = np.frombuffer(urandom(8*n),dtype=np.uint16).reshape(4,-1);
  plain0l = np.frombuffer(urandom(2*n),dtype=np.uint16);
  plain0r = np.frombuffer(urandom(2*n),dtype=np.uint16);
  plain1l = plain0l ^ diff[0]
  plain1r = plain0r ^ diff[1]
  num_rand_samples = np.sum(Y==0);
  plain1l[Y==0] = np.frombuffer(urandom(2*num_rand_samples),dtype=np.uint16);
  plain1r[Y==0] = np.frombuffer(urandom(2*num_rand_samples),dtype=np.uint16);
  ks = expand_key(keys, nr);
  # 一阶差分
  ctdata0l, ctdata0r = encrypt((plain0l, plain0r), ks);
  ctdata1l, ctdata1r = encrypt((plain1l, plain1r), ks);

  # 二阶差分
  base_vector1 = (0x0000,0x0001)
  base_vector2 = (0x0000,0x0010)
  c0_1l,c0_1r = encrypt((plain0l ^ base_vector1[0], plain0r ^ base_vector1[1]), ks);
  c0_2l,c0_2r = encrypt((plain0l ^ base_vector2[0], plain0r ^ base_vector2[1]), ks);
  c0_3l,c0_3r = encrypt((plain0l ^ base_vector1[0] ^ base_vector2[0], plain0r ^ base_vector1[1] ^ base_vector2[1]), ks);
  c1_1l,c1_1r = encrypt((plain1l ^ base_vector1[0], plain1r ^ base_vector1[1]), ks);
  c1_2l,c1_2r = encrypt((plain1l ^ base_vector2[0], plain1r ^ base_vector2[1]), ks);
  c1_3l,c1_3r = encrypt((plain1l ^ base_vector1[0] ^ base_vector2[0], plain1r ^ base_vector1[1] ^ base_vector2[1]), ks);

  X = convert_to_binary([ctdata0l ^ ctdata1l, ctdata0r ^ ctdata1r,
  c0_1l ^ c1_1l, c0_1r ^ c1_1r, c0_2l ^ c1_2l, c0_2r ^ c1_2r, c0_3l ^ c1_3l, c0_3r ^ c1_3r]);

  Y = one_hot_encode_binary(Y);
  return(X,Y);
