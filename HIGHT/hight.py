import numpy as np
from os import urandom
import random

def WORD_SIZE():
    return(8);

MASK_VAL = 2 ** WORD_SIZE() - 1;
"""掩码：用于截断至 WORD_SIZE 位。"""

def one_hot_encode_binary(y):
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
    return (((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k)));

def ror(x,k):
    """循环右移（按 WORD_SIZE 截断）。"""
    return ((x >> k) | ((x << (WORD_SIZE() - k)) & MASK_VAL));

def F0(x):
  """轮函数F0"""
  x = rol(x,1) ^ rol(x,2) ^ rol(x,7)
  return x

def F1(x):
  """轮函数F1"""
  x = rol(x,3) ^ rol(x,4) ^ rol(x,6)
  return x

def F0_batch(x):
  """轮函数F0"""
  x = rol_batch(x, 1) ^ rol_batch(x, 2) ^ rol_batch(x, 7);
  return x;

def F1_batch(x):
  """轮函数F1"""
  x = rol_batch(x, 3) ^ rol_batch(x, 4) ^ rol_batch(x, 6);
  return x;

def rol_batch(x, k):
  """循环左移"""
  return ((x << k) & MASK_VAL) | (x >> (WORD_SIZE() - k));


def key_schedule_batch(master_keys: np.ndarray, rounds: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """
    HIGHT批量密钥调度算法
    :param master_keys: (n, 16) 形状的 uint8 数组，每个样本16字节主密钥
    :param rounds: 轮次
    :return: (WK, SK) - WK: (n, 8) 白化密钥, SK: (n, 128) 子密钥
    """
    n = master_keys.shape[0];
    if master_keys.shape[1] != 16:
        raise ValueError("主密钥必须是16字节（128位）");
    
    # 1. 生成白化密钥WK
    WK = np.zeros((n, 8), dtype=np.uint8);
    WK[:, 0:4] = master_keys[:, 12:16];  # WK0-WK3 = MK12-MK15
    WK[:, 4:8] = master_keys[:, 0:4];    # WK4-WK7 = MK0-MK3
    
    # 2. 生成常量δ（LFSR序列）
    s = [0] * 134;
    s[0], s[1], s[2], s[3], s[4], s[5], s[6] = 0x02, 0x12, 0x02, 0x12, 0x12, 0x02, 0x12;
    for t in range(7, 134):
        s[t] = s[t-2] ^ s[t-7];
    delta = np.array(s[:128], dtype=np.uint8);
    
    # 3. 生成子密钥SK
    SK = np.zeros((n, 128), dtype=np.uint8);
    # 转换为 uint16 避免溢出
    master_keys_16 = master_keys.astype(np.uint16);
    delta_16 = delta.astype(np.uint16);
    for i in range(8):  # 8个组，每组16个密钥
        for j in range(8):
            mk_idx = (j - i) % 8;
            # 生成前8个SK
            sk_idx1 = 16 * i + j;
            SK[:, sk_idx1] = ((master_keys_16[:, mk_idx] + delta_16[sk_idx1]) % 256).astype(np.uint8);
            # 生成后8个SK
            sk_idx2 = 16 * i + j + 8;
            SK[:, sk_idx2] = ((master_keys_16[:, mk_idx + 8] + delta_16[sk_idx2]) % 256).astype(np.uint8);
    
    return WK, SK;

def key_schedule(master_key: bytes) -> tuple[list[int], list[int]]:
    """
    HIGHT密钥调度算法
    :param master_key: 16字节（128位）主密钥
    :return: (WK, SK) - 8字节白化密钥 + 128字节子密钥
    """
    if len(master_key) != 16:
        raise ValueError("主密钥必须是16字节（128位）")
    
    # 1. 生成白化密钥WK
    WK = [0] * 8
    for i in range(4):
        WK[i] = master_key[12 + i]  # WK0-WK3 = MK12-MK15
    for i in range(4, 8):
        WK[i] = master_key[i - 4]    # WK4-WK7 = MK0-MK3
    
    # 2. 生成常量δ（LFSR序列）
    s = [0] * 134  # s[0]~s[133]
    s[0], s[1], s[2], s[3], s[4], s[5], s[6] = 0x02, 0x12, 0x02, 0x12, 0x12, 0x02, 0x12
    for t in range(7, 134):
        s[t] = s[t-2] ^ s[t-7]  # LFSR反馈多项式
    delta = s[:128]  # δ[0]~δ[127]
    
    # 3. 生成子密钥SK（128字节）
    SK = [0] * 128
    for i in range(8):  # 8个组，每组16个密钥
        for j in range(8):
            mk_idx = (j - i) % 8
            # 生成前8个SK
            sk_idx1 = 16 * i + j
            SK[sk_idx1] = (master_key[mk_idx] + delta[sk_idx1]) % 256
            # 生成后8个SK
            sk_idx2 = 16 * i + j + 8
            SK[sk_idx2] = (master_key[mk_idx + 8] + delta[sk_idx2]) % 256
    
    return WK, SK


def hight_encrypt_batch(plaintexts: np.ndarray, master_keys: np.ndarray, rounds: int = 32) -> np.ndarray:
    """
    HIGHT加密函数
    :param plaintexts: (n, 8) 形状的 uint8 数组，每个样本8字节
    :param master_keys: (n, 16) 形状的 uint8 数组，每个样本16字节密钥
    :param rounds: 加密轮次（1~32）
    :return: (n, 8) 形状的 uint8 数组，每个样本8字节密文
    """
    n = plaintexts.shape[0];
    if plaintexts.shape[1] != 8:
        raise ValueError("明文必须是8字节");
    if master_keys.shape[0] != n or master_keys.shape[1] != 16:
        raise ValueError("密钥数量必须与明文数量一致，且每个密钥16字节");
    if not (1 <= rounds <= 32):
        raise ValueError("轮次必须在1~32之间");
    
    # 批量密钥调度
    WK, SK = key_schedule_batch(master_keys, rounds);
    
    # 初始变换（批量）- 使用 uint16 避免溢出
    X = np.zeros((n, 8), dtype=np.uint8);
    plaintexts_16 = plaintexts.astype(np.uint16);
    WK_16 = WK.astype(np.uint16);
    X[:, 0] = ((plaintexts_16[:, 0] + WK_16[:, 0]) % 256).astype(np.uint8);
    X[:, 1] = plaintexts[:, 1];
    X[:, 2] = (plaintexts[:, 2] ^ WK[:, 1]);
    X[:, 3] = plaintexts[:, 3];
    X[:, 4] = ((plaintexts_16[:, 4] + WK_16[:, 2]) % 256).astype(np.uint8);
    X[:, 5] = plaintexts[:, 5];
    X[:, 6] = (plaintexts[:, 6] ^ WK[:, 3]);
    X[:, 7] = plaintexts[:, 7];
    
    # 轮函数（批量）
    for i in range(rounds):
        Xi = X.copy();
        Xi_16 = Xi.astype(np.uint16);
        # 状态置换
        X[:, 1] = Xi[:, 0];
        X[:, 3] = Xi[:, 2];
        X[:, 5] = Xi[:, 4];
        X[:, 7] = Xi[:, 6];
        
        # 子密钥选择（每轮4个连续子密钥）
        sk0 = SK[:, 4 * i + 0];
        sk1 = SK[:, 4 * i + 1];
        sk2 = SK[:, 4 * i + 2];
        sk3 = SK[:, 4 * i + 3];
        sk0_16 = sk0.astype(np.uint16);
        sk1_16 = sk1.astype(np.uint16);
        sk2_16 = sk2.astype(np.uint16);
        sk3_16 = sk3.astype(np.uint16);
        
        # 轮函数计算（批量）- 使用 uint16 避免溢出
        F0_result = F0_batch(Xi[:, 6]).astype(np.uint16);
        F1_result_0 = F1_batch(Xi[:, 0]).astype(np.uint16);
        F0_result_2 = F0_batch(Xi[:, 2]).astype(np.uint16);
        F1_result_4 = F1_batch(Xi[:, 4]).astype(np.uint16);
        
        X[:, 0] = (Xi[:, 7] ^ ((F0_result + sk3_16) % 256).astype(np.uint8));
        X[:, 2] = ((Xi_16[:, 1] + (F1_result_0 ^ sk2_16)) % 256).astype(np.uint8);
        X[:, 4] = (Xi[:, 3] ^ ((F0_result_2 + sk1_16) % 256).astype(np.uint8));
        X[:, 6] = ((Xi_16[:, 5] + (F1_result_4 ^ sk0_16)) % 256).astype(np.uint8);
    
    # 最终变换（批量）- 使用 uint16 避免溢出
    C = np.zeros((n, 8), dtype=np.uint8);
    X_16 = X.astype(np.uint16);
    C[:, 0] = ((X_16[:, 1] + WK_16[:, 4]) % 256).astype(np.uint8);
    C[:, 1] = X[:, 2];
    C[:, 2] = (X[:, 3] ^ WK[:, 5]);
    C[:, 3] = X[:, 4];
    C[:, 4] = ((X_16[:, 5] + WK_16[:, 6]) % 256).astype(np.uint8);
    C[:, 5] = X[:, 6];
    C[:, 6] = (X[:, 7] ^ WK[:, 7]);
    C[:, 7] = X[:, 0];
    
    return np.flip(C, axis=1);

def hight_encrypt(plaintext: bytes, master_key: bytes, rounds: int = 32) -> bytes:
    """
    HIGHT加密函数
    :param plaintext: 8字节（64位）明文
    :param master_key: 16字节（128位）主密钥
    :param rounds: 加密轮次（1~32，默认32轮全轮加密）
    :return: 8字节（64位）密文
    """
    # 输入验证
    if len(plaintext) != 8:
        raise ValueError("明文必须是8字节（64位）")
    if len(master_key) != 16:
        raise ValueError("主密钥必须是16字节（128位）")
    if not (1 <= rounds <= 32):
        raise ValueError("轮次必须在1~32之间")
    
    # 密钥调度
    WK, SK = key_schedule(master_key)
    
    # 2. 初始变换（Initial Transformation）
    P = list(plaintext)  # P0~P7（字节序与输入一致）
    X = [0] * 8
    X[0] = (P[0] + WK[0]) % 256
    X[1] = P[1]
    X[2] = (P[2] ^ WK[1]) % 256
    X[3] = P[3]
    X[4] = (P[4] + WK[2]) % 256
    X[5] = P[5]
    X[6] = (P[6] ^ WK[3]) % 256
    X[7] = P[7]
    
    # 3. 轮函数（Round Function）
    for i in range(rounds - 1):
        Xi = X.copy()  # 保存当前轮状态
        # 状态置换
        X[1] = Xi[0]
        X[3] = Xi[2]
        X[5] = Xi[4]
        X[7] = Xi[6]
        
        # 子密钥选择（每轮4个连续子密钥）
        sk0 = SK[4 * i + 0]
        sk1 = SK[4 * i + 1]
        sk2 = SK[4 * i + 2]
        sk3 = SK[4 * i + 3]
        
        # 轮函数计算
        X[0] = (Xi[7] ^ ((F0(Xi[6]) + sk3) % 256)) % 256
        X[2] = ((Xi[1] + (F1(Xi[0]) ^ sk2)) % 256) % 256
        X[4] = (Xi[3] ^ ((F0(Xi[2]) + sk1) % 256)) % 256
        X[6] = ((Xi[5] + (F1(Xi[4]) ^ sk0)) % 256) % 256
    
    # 4. 最终变换（Final Transformation）
    C = [0] * 8
    C[0] = (X[1] + WK[4]) % 256
    C[1] = X[2]
    C[2] = (X[3] ^ WK[5]) % 256
    C[3] = X[4]
    C[4] = (X[5] + WK[6]) % 256
    C[5] = X[6]
    C[6] = (X[7] ^ WK[7]) % 256
    C[7] = X[0]
    
    return bytes([C[7], C[6], C[5], C[4], C[3], C[2], C[1], C[0]])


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


#基线训练数据生成器
def make_train_data(n, nr, diff):
  """生成训练数据。

  n: 样本数；nr: 轮数；diff: 输入差分。
  Y=1: 使用固定差分；Y=0: 使用随机第二明文。
  返回 (X, Y)。"""
  Y = np.frombuffer(urandom(n), dtype=np.uint8); Y = Y & 1;
  
  # 生成密钥：每个密钥16字节（128位）
  keys_bytes = np.frombuffer(urandom(16*n), dtype=np.uint8).reshape(n, 16);
  
  # 生成明文：每个明文8字节（64位）
  plain00 = np.frombuffer(urandom(8*n), dtype=np.uint64);
  plain10 = plain00 ^ diff;
  
  num_rand_samples = np.sum(Y==0);
  plain10[Y==0] = np.frombuffer(urandom(8*num_rand_samples), dtype=np.uint64);
  
  # 将明文转换为字节数组
  plain00_bytes = np.zeros((n, 8), dtype=np.uint8);
  plain10_bytes = np.zeros((n, 8), dtype=np.uint8);
  for i in range(n):
    plain00_bytes[i] = np.frombuffer(int(plain00[i]).to_bytes(8, 'big'), dtype=np.uint8);
    plain10_bytes[i] = np.frombuffer(int(plain10[i]).to_bytes(8, 'big'), dtype=np.uint8);
  
  # 二阶差分的基向量
  base_vector1 = 0x0000000000000001;
  base_vector2 = 0x0000000000000010;
  
  # 批量加密：一阶差分
  print(f"开始批量加密 {n} 个样本（一阶差分）...");
  c0 = hight_encrypt_batch(plain00_bytes, keys_bytes, nr);
  c1 = hight_encrypt_batch(plain10_bytes, keys_bytes, nr);
  
  # 批量加密：二阶差分
  print(f"开始批量加密 {n} 个样本（二阶差分）...");
  plain00_1_uint64 = plain00 ^ base_vector1;
  plain00_2_uint64 = plain00 ^ base_vector2;
  plain00_3_uint64 = plain00 ^ base_vector1 ^ base_vector2;
  plain10_1_uint64 = plain10 ^ base_vector1;
  plain10_2_uint64 = plain10 ^ base_vector2;
  plain10_3_uint64 = plain10 ^ base_vector1 ^ base_vector2;
  
  plain00_1_bytes = plain00_1_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  plain00_2_bytes = plain00_2_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  plain00_3_bytes = plain00_3_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  plain10_1_bytes = plain10_1_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  plain10_2_bytes = plain10_2_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  plain10_3_bytes = plain10_3_uint64.view(np.uint8).reshape(n, 8)[:, ::-1];
  
  c0_1 = hight_encrypt_batch(plain00_1_bytes, keys_bytes, nr);
  c0_2 = hight_encrypt_batch(plain00_2_bytes, keys_bytes, nr);
  c0_3 = hight_encrypt_batch(plain00_3_bytes, keys_bytes, nr);
  c1_1 = hight_encrypt_batch(plain10_1_bytes, keys_bytes, nr);
  c1_2 = hight_encrypt_batch(plain10_2_bytes, keys_bytes, nr);
  c1_3 = hight_encrypt_batch(plain10_3_bytes, keys_bytes, nr);
  
  print(f"加密完成，开始计算差分特征...");
  
  # 计算差分（异或）：c0 ^ c1 的每个字节
  diff1_bytes = c0 ^ c1;
  diff2_1_bytes = c0_1 ^ c1_1;
  diff2_2_bytes = c0_2 ^ c1_2;
  diff2_3_bytes = c0_3 ^ c1_3;
  
  X = convert_to_binary([
    diff1_bytes[:, 0], diff1_bytes[:, 1], diff1_bytes[:, 2], diff1_bytes[:, 3],
    diff1_bytes[:, 4], diff1_bytes[:, 5], diff1_bytes[:, 6], diff1_bytes[:, 7],
    diff2_1_bytes[:, 0], diff2_1_bytes[:, 1], diff2_1_bytes[:, 2], diff2_1_bytes[:, 3],
    diff2_1_bytes[:, 4], diff2_1_bytes[:, 5], diff2_1_bytes[:, 6], diff2_1_bytes[:, 7],
    diff2_2_bytes[:, 0], diff2_2_bytes[:, 1], diff2_2_bytes[:, 2], diff2_2_bytes[:, 3],
    diff2_2_bytes[:, 4], diff2_2_bytes[:, 5], diff2_2_bytes[:, 6], diff2_2_bytes[:, 7],
    diff2_3_bytes[:, 0], diff2_3_bytes[:, 1], diff2_3_bytes[:, 2], diff2_3_bytes[:, 3],
    diff2_3_bytes[:, 4], diff2_3_bytes[:, 5], diff2_3_bytes[:, 6], diff2_3_bytes[:, 7],
  ]);

  Y = one_hot_encode_binary(Y);
  return(X,Y);

if __name__ == "__main__":

    X_train, Y_train = make_train_data(n=1000, nr=15, diff=0x0000010000000000)
    print(f"\n训练数据 - 特征形状: {X_train.shape}, 标签形状: {Y_train.shape}")
    print(f"真实差分样本数: {np.sum(Y_train[:, 1])}, 随机差分样本数: {np.sum(Y_train[:, 0])}")