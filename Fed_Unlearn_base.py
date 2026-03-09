# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:29:20 2020
@author: user
修复：解决返回值数量不匹配报错，保留所有原版逻辑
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

# ourself libs
from model_initiation import model_init
from data_preprocess import data_set
from FL_base import fedavg, global_train_once, FL_Train, FL_Retrain


def federated_learning_unlearning(init_global_model, client_loaders, test_loader, FL_params):
    # all_global_models, all_client_models 为保存起来所有的old FL models
    print(5 * "#" + "  Federated Learning Start" + 5 * "#")
    std_time = time.time()
    old_GMs, old_CMs = FL_Train(init_global_model, client_loaders, test_loader, FL_params)
    end_time = time.time()
    time_learn = (std_time - end_time)
    print(5 * "#" + "  Federated Learning End" + 5 * "#")

    print('\n')
    """4.2 unlearning  a client，Federated Unlearning"""
    print(5 * "#" + "  Federated Unlearning Start  " + 5 * "#")
    std_time = time.time()
    # Set the parameter IF_unlearning =True so that global_train_once skips forgotten users and saves computing time
    FL_params.if_unlearning = True
    # Set the parameter forget_client_IDx to mark the user's IDX that needs to be forgotten
    FL_params.forget_client_idx = 2
    unlearn_GMs = unlearning(old_GMs, old_CMs, client_loaders, test_loader, FL_params)
    end_time = time.time()
    time_unlearn = (std_time - end_time)
    print(5 * "#" + "  Federated Unlearning End  " + 5 * "#")

    print('\n')
    """4.3 unlearning a client，Federated Unlearning without calibration"""
    print(5 * "#" + "  Federated Unlearning without Calibration Start  " + 5 * "#")
    std_time = time.time()
    # 修复点1：补充缺失的参数（原版调用时漏传了test_loader）
    uncali_unlearn_GMs = unlearning_without_cali(old_GMs, old_CMs, FL_params, test_loader)
    end_time = time.time()
    time_unlearn_no_cali = (std_time - end_time)
    print(5 * "#" + "  Federated Unlearning without Calibration End  " + 5 * "#")

    # 原版重训练逻辑保留（注释不动）
    # if(FL_params.if_retrain):
    #     print('\n')
    #     print(5*"#"+"  Federated Retraining Start  "+5*"#")
    #     std_time = time.time()
    #     retrain_GMs = FL_Retrain(init_global_model, client_loaders, test_loader, FL_params)
    #     end_time = time.time()
    #     time_retrain = (std_time - end_time)
    #     print(5*"#"+"  Federated Retraining End  "+5*"#")
    # else:
    #     print('\n')
    #     print(5*"#"+"  No Retraining "+5*"#")
    #     retrain_GMs = list()

    print(" Learning time consuming = {} secods".format(-time_learn))
    print(" Unlearning time consuming = {} secods".format(-time_unlearn))
    print(" Unlearning no Cali time consuming = {} secods".format(-time_unlearn_no_cali))
    # print(" Retraining time consuming = {} secods".format(-time_retrain))

    # 修复点2：只返回3个值（匹配主文件的接收逻辑），old_CMs暂不返回（如需使用可在主文件中单独处理）
    return old_GMs, unlearn_GMs, uncali_unlearn_GMs


def unlearning(old_GMs, old_CMs, client_data_loaders, test_loader, FL_params):
    """
    原版unlearning函数逻辑完全保留（仅注释格式优化）
    """
    if (FL_params.if_unlearning == False):
        raise ValueError('FL_params.if_unlearning should be set to True, if you want to unlearning with a certain user')

    if (not (FL_params.forget_client_idx in range(FL_params.N_client))):
        raise ValueError('FL_params.forget_client_idx is note assined correctly, forget_client_idx should in {}'.format(
            range(FL_params.N_client)))
    if (FL_params.unlearn_interval == 0 or FL_params.unlearn_interval > FL_params.global_epoch):
        raise ValueError(
            'FL_params.unlearn_interval should not be 0, or larger than the number of FL_params.global_epoch')

    old_global_models = copy.deepcopy(old_GMs)
    old_client_models = copy.deepcopy(old_CMs)

    forget_client = FL_params.forget_client_idx
    for ii in range(FL_params.global_epoch):
        temp = old_client_models[ii * FL_params.N_client: ii * FL_params.N_client + FL_params.N_client]
        temp.pop(forget_client)  # During Unlearn, the model saved by the forgotten user pops up
        old_client_models.append(temp)
    old_client_models = old_client_models[-FL_params.global_epoch:]

    GM_intv = np.arange(0, FL_params.global_epoch + 1, FL_params.unlearn_interval, dtype=np.int16)
    CM_intv = GM_intv - 1
    CM_intv = CM_intv[1:]

    selected_GMs = [old_global_models[ii] for ii in GM_intv]
    selected_CMs = [old_client_models[jj] for jj in CM_intv]

    """1. First, complete the model overlay from the initial model to the first round of global train"""
    epoch = 0
    unlearn_global_models = list()
    unlearn_global_models.append(copy.deepcopy(selected_GMs[0]))

    new_global_model = fedavg(selected_CMs[epoch])
    unlearn_global_models.append(copy.deepcopy(new_global_model))
    print("Federated Unlearning Global Epoch  = {}".format(epoch))

    """2. Then, the first round of global model as a starting point, the model is gradually corrected"""
    CONST_local_epoch = copy.deepcopy(FL_params.local_epoch)
    FL_params.local_epoch = np.ceil(FL_params.local_epoch * FL_params.forget_local_epoch_ratio)
    FL_params.local_epoch = np.int16(FL_params.local_epoch)

    CONST_global_epoch = copy.deepcopy(FL_params.global_epoch)
    FL_params.global_epoch = CM_intv.shape[0]

    print('Local Calibration Training epoch = {}'.format(FL_params.local_epoch))
    for epoch in range(FL_params.global_epoch):
        if (epoch == 0):
            continue
        print("Federated Unlearning Global Epoch  = {}".format(epoch))
        global_model = unlearn_global_models[epoch]

        new_client_models = global_train_once(global_model, client_data_loaders, test_loader, FL_params)

        new_GM = unlearning_step_once(selected_CMs[epoch], new_client_models, selected_GMs[epoch + 1], global_model)

        unlearn_global_models.append(new_GM)
    FL_params.local_epoch = CONST_local_epoch
    FL_params.global_epoch = CONST_global_epoch
    return unlearn_global_models


def unlearning_step_once(old_client_models, new_client_models, global_model_before_forget, global_model_after_forget):
    """
    原版unlearning_step_once函数逻辑完全保留
    """
    old_param_update = dict()  # Model Params： oldCM - oldGM_t
    new_param_update = dict()  # Model Params： newCM - newGM_t

    new_global_model_state = global_model_after_forget.state_dict()  # newGM_t

    return_model_state = dict()  # newGM_t + ||oldCM - oldGM_t||*(newCM - newGM_t)/||newCM - newGM_t||

    assert len(old_client_models) == len(new_client_models)

    for layer in global_model_before_forget.state_dict().keys():
        old_param_update[layer] = 0 * global_model_before_forget.state_dict()[layer]
        new_param_update[layer] = 0 * global_model_before_forget.state_dict()[layer]

        return_model_state[layer] = 0 * global_model_before_forget.state_dict()[layer]

        for ii in range(len(new_client_models)):
            old_param_update[layer] += old_client_models[ii].state_dict()[layer]
            new_param_update[layer] += new_client_models[ii].state_dict()[layer]
        old_param_update[layer] /= (ii + 1)  # Model Params： oldCM
        new_param_update[layer] /= (ii + 1)  # Model Params： newCM

        old_param_update[layer] = old_param_update[layer] - global_model_before_forget.state_dict()[
            layer]  # 参数： oldCM - oldGM_t
        new_param_update[layer] = new_param_update[layer] - global_model_after_forget.state_dict()[
            layer]  # 参数： newCM - newGM_t

        step_length = torch.norm(old_param_update[layer])  # ||oldCM - oldGM_t||
        step_direction = new_param_update[layer] / torch.norm(
            new_param_update[layer])  # (newCM - newGM_t)/||newCM - newGM_t||

        return_model_state[layer] = new_global_model_state[layer] + step_length * step_direction

    return_global_model = copy.deepcopy(global_model_after_forget)
    return_global_model.load_state_dict(return_model_state)

    return return_global_model


def unlearning_without_cali(old_global_models, old_client_models, FL_params, test_loader=None):
    """
    修复：补充test_loader参数（兼容调用），原版逻辑完全保留
    """
    if (FL_params.if_unlearning == False):
        raise ValueError('FL_params.if_unlearning should be set to True, if you want to unlearning with a certain user')

    if (not (FL_params.forget_client_idx in range(FL_params.N_client))):
        raise ValueError('FL_params.forget_client_idx is note assined correctly, forget_client_idx should in {}'.format(
            range(FL_params.N_client)))
    forget_client = FL_params.forget_client_idx

    for ii in range(FL_params.global_epoch):
        temp = old_client_models[ii * FL_params.N_client: ii * FL_params.N_client + FL_params.N_client]
        temp.pop(forget_client)
        old_client_models.append(temp)
    old_client_models = old_client_models[-FL_params.global_epoch:]

    uncali_global_models = list()
    uncali_global_models.append(copy.deepcopy(old_global_models[0]))
    epoch = 0
    uncali_global_model = fedavg(old_client_models[epoch])
    uncali_global_models.append(copy.deepcopy(uncali_global_model))
    print("Federated Unlearning without Clibration Global Epoch  = {}".format(epoch))

    old_param_update = dict()  # (oldCM_t - oldGM_t)
    return_model_state = dict()  # newGM_t+1

    for epoch in range(FL_params.global_epoch):
        if (epoch == 0):
            continue
        print("Federated Unlearning Global Epoch  = {}".format(epoch))

        current_global_model = uncali_global_models[epoch]  # newGM_t
        current_client_models = old_client_models[epoch]  # oldCM_t
        old_global_model = old_global_models[epoch]  # oldGM_t

        for layer in current_global_model.state_dict().keys():
            # State variable initialization
            old_param_update[layer] = 0 * current_global_model.state_dict()[layer]
            return_model_state[layer] = 0 * current_global_model.state_dict()[layer]

            for ii in range(len(current_client_models)):
                old_param_update[layer] += current_client_models[ii].state_dict()[layer]
            old_param_update[layer] /= (ii + 1)  # oldCM_t

            old_param_update[layer] = old_param_update[layer] - old_global_model.state_dict()[
                layer]  # 参数： oldCM_t - oldGM_t

            return_model_state[layer] = current_global_model.state_dict()[layer] + old_param_update[
                layer]  # newGM_t + (oldCM_t - oldGM_t)

        return_global_model = copy.deepcopy(old_global_models[0])
        return_global_model.load_state_dict(return_model_state)

        uncali_global_models.append(return_global_model)

    return uncali_global_models