# -*- coding: utf-8 -*-
"""
FedEraser 核心主文件（适配修改后的Fed_Unlearn_base，可直接运行）
"""
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
from torch.utils.data import DataLoader, Dataset
import copy
from sklearn.metrics import accuracy_score
import numpy as np
import time

# 导入自定义模块
from model_initiation import model_init
from data_preprocess import data_init
from FL_base import global_train_once, fedavg, test, FL_Train, FL_Retrain
from Fed_Unlearn_base import federated_learning_unlearning
from membership_inference import train_attack_model, attack

"""Step 0. 初始化参数（彻底解决冲突）"""


class Arguments():
    def __init__(self):
        # 联邦学习基础设置（MNIST专用）
        self.N_total_client = 100
        self.N_client = 10
        self.data_name = 'mnist'
        self.global_epoch = 20
        self.local_epoch = 10

        # 训练设置（CPU兼容）
        self.local_batch_size = 64
        self.local_lr = 0.005
        self.test_batch_size = 64
        self.seed = 1
        self.save_all_model = True
        self.cuda_state = torch.cuda.is_available()
        self.use_gpu = self.cuda_state
        self.train_with_test = False

        # 遗忘设置（核心：和Fed_Unlearn_base中的参数匹配）
        self.unlearn_interval = 1  # 新增：适配unlearning函数的参数检查
        self.forget_client_idx = 2  # 遗忘客户端索引（和base中一致）
        self.forget_local_epoch_ratio = 0.5  # 新增：校准遗忘的本地轮次比例
        self.if_retrain = True  # 保留重训练
        self.if_unlearning = True  # 保留遗忘


def Federated_Unlearning():
    """核心执行函数"""
    FL_params = Arguments()
    torch.manual_seed(FL_params.seed)

    # Step1. 打印配置
    print(60 * '=')
    print(f"使用数据集: {FL_params.data_name} | GPU可用: {FL_params.cuda_state}")

    # Step2. 加载数据和模型
    print(60 * '=')
    print("加载数据和初始化模型...")
    init_global_model = model_init(FL_params.data_name)
    client_all_loaders, test_loader = data_init(FL_params)

    # 选择客户端
    selected_clients = np.random.choice(range(FL_params.N_total_client), size=FL_params.N_client, replace=False)
    client_loaders = [client_all_loaders[idx] for idx in selected_clients]

    # Step3. 联邦学习+遗忘（核心：适配修改后的返回值）
    print(60 * '=')
    print("开始联邦学习和遗忘训练...")
    # ✅ 关键：接收3个值，和修改后的Fed_Unlearn_base返回值完全匹配
    old_GMs, unlearn_GMs, uncali_unlearn_GMs = federated_learning_unlearning(
        init_global_model, client_loaders, test_loader, FL_params
    )

    # Step4. 重训练（单独执行，避免冲突）
    if FL_params.if_retrain:
        print(60 * '=')
        print("开始重训练...")
        t1 = time.time()
        # 重训练时临时调整参数
        FL_params.if_unlearning = False  # 重训练不需要跳过客户端
        retrain_GMs = FL_Retrain(init_global_model, client_loaders, test_loader, FL_params)
        FL_params.if_unlearning = True  # 恢复参数
        t2 = time.time()
        print(f"重训练耗时: {t2 - t1:.2f} 秒")

    # Step5. 成员推理攻击（增加异常处理，避免索引越界）
    print(60 * '=')
    print("开始成员推理攻击...")
    # 修复：确保T_epoch在有效范围内
    T_epoch = -1 if len(old_GMs) > 0 else len(old_GMs) - 1
    if len(old_GMs) == 0:
        print("⚠️ 警告：原始模型列表为空，跳过成员推理攻击")
        return

    old_GM = old_GMs[T_epoch]
    # 兼容：train_attack_model可能的参数差异
    try:
        attack_model = train_attack_model(old_GM, client_loaders, test_loader, FL_params)
    except Exception as e:
        print(f"⚠️ 训练攻击模型时出错: {e}，跳过攻击阶段")
        return

    # 攻击原始模型
    print(f"\n攻击原始模型 (Epoch {T_epoch})")
    target_model = old_GMs[T_epoch]
    try:
        ACC_old, PRE_old = attack(target_model, attack_model, client_loaders, test_loader, FL_params)
    except Exception as e:
        print(f"攻击原始模型出错: {e}")
        ACC_old, PRE_old = 0.0, 0.0

    # 攻击重训练模型
    ACC_retrain, PRE_retrain = 0.0, 0.0
    if FL_params.if_retrain and 'retrain_GMs' in locals() and len(retrain_GMs) > 0:
        print(f"攻击重训练模型 (Epoch {T_epoch})")
        try:
            target_model = retrain_GMs[T_epoch]
            ACC_retrain, PRE_retrain = attack(target_model, attack_model, client_loaders, test_loader, FL_params)
        except Exception as e:
            print(f"攻击重训练模型出错: {e}")

    # 攻击遗忘模型
    ACC_unlearn, PRE_unlearn = 0.0, 0.0
    if len(unlearn_GMs) > 0:
        print(f"攻击遗忘模型 (Epoch {T_epoch})")
        try:
            target_model = unlearn_GMs[T_epoch]
            ACC_unlearn, PRE_unlearn = attack(target_model, attack_model, client_loaders, test_loader, FL_params)
        except Exception as e:
            print(f"攻击遗忘模型出错: {e}")

    # 打印最终结果
    print(60 * '=')
    print("最终结果汇总:")
    print(f"原始模型攻击准确率: {ACC_old:.4f}")
    if FL_params.if_retrain:
        print(f"重训练模型攻击准确率: {ACC_retrain:.4f}")
    print(f"遗忘模型攻击准确率: {ACC_unlearn:.4f}")


if __name__ == '__main__':
    start_time = time.time()
    try:
        Federated_Unlearning()
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
    end_time = time.time()
    print(f"\n总实验耗时: {end_time - start_time:.2f} 秒")