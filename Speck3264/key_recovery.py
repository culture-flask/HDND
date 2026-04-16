import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from os import urandom
from datetime import datetime
import json

import speck as sp
from model import ResNet

# ===================== 全局配置 ======================
ATTACK_ROUNDS = 9
DISTINGUISHER_ROUNDS = 7
BASE_DIFF = (0x0040, 0x0000)
DELTA1 = (0x0000, 0x0001)
DELTA2 = (0x0000, 0x0010)
DELTA3 = (0x0000, 0x0011)
MODEL_PATH = 'save_model/7_round_best_model_06.pth'
BATCH_SIZE = 65536
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_STRUCTURES = 128
RANK_SUCCESS_THRESHOLD = 10

# ===================== 攻击结果保存配置 ======================
SAVE_DIR = 'attack_results'
os.makedirs(SAVE_DIR, exist_ok=True)
# 生成唯一的实验ID，用时间戳避免覆盖
EXPERIMENT_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
LOG_FILE = os.path.join(SAVE_DIR, f"attack_log_{EXPERIMENT_ID}.log")
DATA_FILE = os.path.join(SAVE_DIR, f"attack_data_{EXPERIMENT_ID}.npz")

def log_print(message):
    """同时打印到控制台和日志文件"""
    print(message)
    with open(LOG_FILE, 'a', encoding='utf-8') as f:
        f.write(message + '\n')

# ===================== 核心函数 ======================
def batch_decrypt_one_round(ciphertexts, guess_keys):
    N = len(guess_keys)
    WORD_SIZE = sp.WORD_SIZE()
    MASK_VAL = sp.MASK_VAL
    ALPHA = sp.ALPHA()
    BETA = sp.BETA()

    c_L = ciphertexts[:, 0].astype(np.uint16).reshape(1, 8)
    c_R = ciphertexts[:, 1].astype(np.uint16).reshape(1, 8)
    k = guess_keys.astype(np.uint16).reshape(N, 1)

    c1 = c_R ^ c_L
    c1 = ((c1 >> BETA) | ((c1 << (WORD_SIZE - BETA)) & MASK_VAL)).astype(np.uint16)
    c0 = (c_L ^ k).astype(np.uint16)
    c0 = ((c0 - c1) & MASK_VAL).astype(np.uint16)
    c0 = (((c0 << ALPHA) & MASK_VAL) | (c0 >> (WORD_SIZE - ALPHA))).astype(np.uint16)

    c1 = np.broadcast_to(c1, (N, 8)).astype(np.uint16)
    decrypted_states = np.stack([c0, c1], axis=-1)
    return decrypted_states

def batch_convert_to_model_input(batch_decrypted):
    B = batch_decrypted.shape[0]
    WORD_SIZE = sp.WORD_SIZE()

    P = batch_decrypted[:, 0:4, :]
    Q = batch_decrypted[:, 4:8, :]
    diffs = P ^ Q
    diffs = diffs.reshape(B, 8)

    binary_features = np.zeros((B, 8, WORD_SIZE), dtype=np.uint8)
    for offset in range(WORD_SIZE):
        bit_pos = WORD_SIZE - offset - 1
        binary_features[:, :, offset] = (diffs >> bit_pos) & 1

    return torch.from_numpy(binary_features.astype(np.float32))

def verify_correctness():
    log_print("正在验证向量化逻辑正确性...")
    test_ciphertexts = np.frombuffer(urandom(32), dtype=np.uint16).reshape(8, 2)
    test_keys = np.frombuffer(urandom(2000), dtype=np.uint16)

    batch_dec = batch_decrypt_one_round(test_ciphertexts, test_keys)
    for i, k in enumerate(test_keys):
        native_dec = []
        for (c_L, c_R) in test_ciphertexts:
            p_L, p_R = sp.dec_one_round((c_L, c_R), k)
            native_dec.append([p_L, p_R])
        native_dec = np.array(native_dec)
        if not np.array_equal(batch_dec[i], native_dec):
            raise RuntimeError(f"向量化解密错误，密钥0x{k:04x}结果不匹配")
    log_print("✅ 向量化解密验证通过，与原生逻辑100%一致")

    test_decrypted = np.frombuffer(urandom(32*100), dtype=np.uint16).reshape(100, 8, 2)
    batch_feat = batch_convert_to_model_input(test_decrypted).numpy()
    for i in range(100):
        dec = test_decrypted[i]
        P = dec[0:4, :]
        Q = dec[4:8, :]
        diffs = []
        for j in range(4):
            diffs.append(P[j,0]^Q[j,0])
            diffs.append(P[j,1]^Q[j,1])
        diffs_arr = np.array(diffs, dtype=np.uint16).reshape(-1,1)
        native_feat = sp.convert_to_binary(diffs_arr).reshape(8,16)
        if not np.array_equal(batch_feat[i], native_feat):
            raise RuntimeError(f"向量化特征转换错误，第{i}个样本结果不匹配")
    log_print("✅ 向量化特征转换验证通过，与原生逻辑100%一致")
    log_print("="*60)

def generate_8plaintext_structure(base_diff=BASE_DIFF):
    C1_L = np.frombuffer(urandom(2), dtype=np.uint16)[0]
    C1_R = np.frombuffer(urandom(2), dtype=np.uint16)[0]
    D1_L = C1_L ^ base_diff[0]
    D1_R = C1_R ^ base_diff[1]

    P1_L, P1_R = sp.dec_one_round((C1_L, C1_R), 0x0000)
    Q1_L, Q1_R = sp.dec_one_round((D1_L, D1_R), 0x0000)

    P2_L, P2_R = P1_L ^ DELTA1[0], P1_R ^ DELTA1[1]
    P3_L, P3_R = P1_L ^ DELTA2[0], P1_R ^ DELTA2[1]
    P4_L, P4_R = P1_L ^ DELTA3[0], P1_R ^ DELTA3[1]

    Q2_L, Q2_R = Q1_L ^ DELTA1[0], Q1_R ^ DELTA1[1]
    Q3_L, Q3_R = Q1_L ^ DELTA2[0], Q1_R ^ DELTA2[1]
    Q4_L, Q4_R = Q1_L ^ DELTA3[0], Q1_R ^ DELTA3[1]

    plaintexts = np.array([
        [P1_L, P1_R], [P2_L, P2_R], [P3_L, P3_R], [P4_L, P4_R],
        [Q1_L, Q1_R], [Q2_L, Q2_R], [Q3_L, Q3_R], [Q4_L, Q4_R]
    ], dtype=np.uint16)
    return plaintexts

# ===================== 单次攻击函数 ======================
def key_recovery_attack_single_trial(model):
    # 生成随机主密钥与9轮子密钥
    master_key = np.frombuffer(urandom(8), dtype=np.uint16).reshape(4)
    ks = sp.expand_key(master_key, ATTACK_ROUNDS)
    real_last_subkey = ks[-1]  # 真实最后一轮子密钥
    log_print(f"真实最后一轮子密钥: 0x{real_last_subkey:04x}")

    # 生成多个明文结构并加密
    log_print(f"生成{NUM_STRUCTURES}个明文结构并加密...")
    plaintext_structures = []
    ciphertext_structures = []
    for _ in range(NUM_STRUCTURES):
        plaintexts = generate_8plaintext_structure()
        plaintext_structures.append(plaintexts)
        ciphertexts = []
        for (L, R) in plaintexts:
            c_L, c_R = sp.encrypt((L, R), ks)
            ciphertexts.append([c_L, c_R])
        ciphertext_structures.append(np.array(ciphertexts, dtype=np.uint16))
    plaintext_structures = np.array(plaintext_structures)
    ciphertext_structures = np.array(ciphertext_structures)
    log_print("加密完成，开始密钥搜索...")

    # 生成所有候选密钥，分批次处理
    all_subkeys = np.arange(0, 0x10000, dtype=np.uint16)
    total_scores = np.zeros(0x10000, dtype=np.float32)
    num_batches = (0x10000 + BATCH_SIZE - 1) // BATCH_SIZE

    # 批量密钥搜索
    model.eval()
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="密钥搜索中", total=num_batches):
            batch_start = batch_idx * BATCH_SIZE
            batch_end = min(batch_start + BATCH_SIZE, 0x10000)
            batch_keys = all_subkeys[batch_start:batch_end]

            for ciphertexts in ciphertext_structures:
                decrypted = batch_decrypt_one_round(ciphertexts, batch_keys)
                model_inputs = batch_convert_to_model_input(decrypted).to(DEVICE)
                outputs = model(model_inputs)
                pos_probs = outputs[:, 1].cpu().numpy()
                pos_probs = np.clip(pos_probs, 1e-6, 1 - 1e-6)
                log_likelihood = np.log2(pos_probs / (1 - pos_probs))
                total_scores[batch_start:batch_end] += log_likelihood

    # 按评分排序，计算正确密钥排名
    sorted_subkeys = np.argsort(-total_scores)
    real_key_rank = np.where(sorted_subkeys == real_last_subkey)[0][0]
    is_success = real_key_rank < RANK_SUCCESS_THRESHOLD

    # 返回所有需要的变量
    return (
        is_success, real_key_rank, sorted_subkeys, total_scores,
        master_key, ks, real_last_subkey, all_subkeys,
        plaintext_structures, ciphertext_structures
    )

# ===================== 批量攻击测试 ======================
def batch_attack_test(model, num_trials=10):
    success_count = 0
    rank_list = []
    
    # 用于保存所有攻击数据的列表
    all_trials_data = []

    # 记录攻击配置
    config = {
        "experiment_id": EXPERIMENT_ID,
        "attack_rounds": ATTACK_ROUNDS,
        "distinguisher_rounds": DISTINGUISHER_ROUNDS,
        "model_path": MODEL_PATH,
        "num_structures": NUM_STRUCTURES,
        "batch_size": BATCH_SIZE,
        "rank_success_threshold": RANK_SUCCESS_THRESHOLD,
        "base_diff": [int(x) for x in BASE_DIFF],
        "device": str(DEVICE)
    }

    log_print("\n" + "="*80)
    log_print(f"开始{num_trials}次9轮密钥恢复攻击测试...")
    log_print(f"攻击配置：{json.dumps(config, indent=2, ensure_ascii=False)}")
    log_print("="*80)

    for trial in range(num_trials):
        log_print(f"\n第{trial+1}次攻击：")
        # 接收所有返回的变量
        (
            is_success, real_rank, sorted_subkeys, total_scores,
            master_key, ks, real_last_subkey, all_subkeys,
            plaintext_structures, ciphertext_structures
        ) = key_recovery_attack_single_trial(model)
        
        rank_list.append(real_rank)
        if is_success:
            success_count += 1
            log_print(f"✅ 攻击成功！正确密钥排名：{real_rank+1}")
        else:
            log_print(f"❌ 攻击失败！正确密钥排名：{real_rank+1}")

        # 保存本次攻击的数据到列表
        all_trials_data.append({
            "trial_id": trial + 1,
            "is_success": is_success,
            "real_last_subkey": int(real_last_subkey),
            "real_key_rank": real_rank,
            "master_key": master_key,
            "all_subkeys": all_subkeys,
            "total_scores": total_scores,
            "sorted_subkeys": sorted_subkeys,
            "plaintext_structures": plaintext_structures,
            "ciphertext_structures": ciphertext_structures
        })

    # 统计结果
    log_print("\n" + "="*80)
    log_print(f"攻击测试完成，总次数：{num_trials}")
    log_print(f"攻击成功率：{success_count/num_trials*100:.2f}%")
    log_print(f"正确密钥平均排名：{np.mean(rank_list)+1:.2f}")
    log_print(f"正确密钥最佳排名：{np.min(rank_list)+1}")
    log_print(f"正确密钥最差排名：{np.max(rank_list)+1}")
    log_print("="*80)

    # 保存所有数据
    log_print(f"\n正在保存攻击数据到 {DATA_FILE} ...")
    save_dict = {"config": json.dumps(config)}
    for i, trial_data in enumerate(all_trials_data):
        save_dict[f"trial_{i+1}_is_success"] = trial_data["is_success"]
        save_dict[f"trial_{i+1}_real_last_subkey"] = trial_data["real_last_subkey"]
        save_dict[f"trial_{i+1}_real_key_rank"] = trial_data["real_key_rank"]
        save_dict[f"trial_{i+1}_master_key"] = trial_data["master_key"]
        save_dict[f"trial_{i+1}_all_subkeys"] = trial_data["all_subkeys"]
        save_dict[f"trial_{i+1}_total_scores"] = trial_data["total_scores"]
        save_dict[f"trial_{i+1}_sorted_subkeys"] = trial_data["sorted_subkeys"]
        save_dict[f"trial_{i+1}_plaintexts"] = trial_data["plaintext_structures"]
        save_dict[f"trial_{i+1}_ciphertexts"] = trial_data["ciphertext_structures"]
    
    np.savez_compressed(DATA_FILE, **save_dict)
    log_print(f"✅ 攻击数据保存完成！")
    log_print(f"📝 日志文件：{LOG_FILE}")
    log_print(f"💾 数据文件：{DATA_FILE}")

# ===================== 主函数入口 ======================
if __name__ == '__main__':
    # 初始化日志文件
    with open(LOG_FILE, 'w', encoding='utf-8') as f:
        f.write(f"攻击实验日志 - {EXPERIMENT_ID}\n")
        f.write("="*80 + "\n")

    verify_correctness()

    log_print("校验SPECK算法实现...")
    if not sp.check_testvector():
        raise RuntimeError("SPECK算法实现校验失败，请检查speck.py")
    log_print("SPECK算法校验通过！")

    log_print(f"加载模型：{MODEL_PATH}")
    model = ResNet(n=2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    log_print("模型加载完成！")

    batch_attack_test(model, num_trials=1000)