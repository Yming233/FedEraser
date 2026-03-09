# -*- coding: utf-8 -*-
"""
Created on Thu Aug 27 09:39:07 2020
@author: user
"""
import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, TensorDataset
from torchvision import datasets, transforms
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn import preprocessing
from sklearn.model_selection import train_test_split

"""Function: load data"""


def data_init(FL_params):
    # 修复参数命名不一致问题：统一用N_total_client
    kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.cuda_state else {}
    trainset, testset = data_set(FL_params.data_name)

    # 取消训练加载器注释，保证数据加载完整
    train_loader = DataLoader(trainset, batch_size=FL_params.local_batch_size, shuffle=True, **kwargs)
    # 构建测试数据加载器
    test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=True, **kwargs)

    # 将数据均匀分配成N-client份，修复分割逻辑
    split_index = [int(trainset.__len__() / FL_params.N_total_client)] * (FL_params.N_total_client - 1)
    split_index.append(
        int(trainset.__len__() - int(trainset.__len__() / FL_params.N_total_client) * (FL_params.N_total_client - 1)))
    client_dataset = torch.utils.data.random_split(trainset, split_index)

    # 构建每个客户端的数据加载器
    client_loaders = []
    for ii in range(FL_params.N_total_client):
        client_loaders.append(DataLoader(client_dataset[ii], FL_params.local_batch_size, shuffle=True, **kwargs))

    return client_loaders, test_loader


"""Function: load data with shadow dataset"""


def data_init_with_shadow(FL_params):
    # 修复参数命名：统一用N_total_client（避免和N_client混用）
    kwargs = {'num_workers': 0, 'pin_memory': True} if FL_params.cuda_state else {}
    whole_trainset, whole_testset = data_set(FL_params.data_name)

    # 分割主数据集和影子数据集（1:1）
    shadow_split_idx = [int(whole_trainset.__len__() / 2), whole_trainset.__len__() - int(whole_trainset.__len__() / 2)]
    trainset, shadow_trainset = torch.utils.data.random_split(whole_trainset, shadow_split_idx)

    shadow_split_idx = [int(whole_testset.__len__() / 2), whole_testset.__len__() - int(whole_testset.__len__() / 2)]
    testset, shadow_testset = torch.utils.data.random_split(whole_testset, shadow_split_idx)

    # 取消训练加载器注释
    train_loader = DataLoader(trainset, batch_size=FL_params.local_batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(testset, batch_size=FL_params.test_batch_size, shuffle=False, **kwargs)
    shadow_test_loader = DataLoader(shadow_testset, batch_size=FL_params.test_batch_size, shuffle=False, **kwargs)

    # 分割客户端数据
    split_index = [int(trainset.__len__() / FL_params.N_total_client)] * (FL_params.N_total_client - 1)
    split_index.append(
        int(trainset.__len__() - int(trainset.__len__() / FL_params.N_total_client) * (FL_params.N_total_client - 1)))
    client_dataset = torch.utils.data.random_split(trainset, split_index)

    # 分割影子客户端数据
    split_index = [int(shadow_trainset.__len__() / FL_params.N_total_client)] * (FL_params.N_total_client - 1)
    split_index.append(int(shadow_trainset.__len__() - int(shadow_trainset.__len__() / FL_params.N_total_client) * (
                FL_params.N_total_client - 1)))
    shadow_client_dataset = torch.utils.data.random_split(shadow_trainset, split_index)

    # 构建客户端和影子客户端加载器
    client_loaders = []
    shadow_client_loaders = []
    for ii in range(FL_params.N_total_client):
        client_loaders.append(DataLoader(client_dataset[ii], FL_params.local_batch_size, shuffle=False, **kwargs))
        shadow_client_loaders.append(
            DataLoader(shadow_client_dataset[ii], FL_params.local_batch_size, shuffle=False, **kwargs))

    return client_loaders, test_loader, shadow_client_loaders, shadow_test_loader


"""Function: load specific dataset"""


def data_set(data_name):
    if not data_name in ['mnist', 'purchase', 'adult', 'cifar10']:
        raise TypeError('data_name should be a string, including mnist,purchase,adult,cifar10. ')

    # MNIST数据集加载
    if (data_name == 'mnist'):
        trainset = datasets.MNIST('./data', train=True, download=True,
                                  transform=transforms.Compose([
                                      transforms.ToTensor(),
                                      transforms.Normalize((0.1307,), (0.3081,))
                                  ]))
        testset = datasets.MNIST('./data', train=False, download=True,
                                 transform=transforms.Compose([
                                     transforms.ToTensor(),
                                     transforms.Normalize((0.1307,), (0.3081,))
                                 ]))

    # CIFAR10数据集加载（新手优先用这个，下载快、训练快）
    elif (data_name == 'cifar10'):
        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

        trainset = datasets.CIFAR10(root='./data', train=True,
                                    download=True, transform=transform)
        testset = datasets.CIFAR10(root='./data', train=False,
                                   download=True, transform=transform)

    # Purchase数据集加载
    elif (data_name == 'purchase'):
        # 确保data/purchase目录下有purchase_xx.npy和purchase_y2.npy文件
        xx = np.load("./data/purchase/purchase_xx.npy")
        yy = np.load("./data/purchase/purchase_y2.npy")
        X_train, X_test, y_train, y_test = train_test_split(xx, yy, test_size=0.2, random_state=42)

        X_train_tensor = torch.Tensor(X_train).type(torch.FloatTensor)
        X_test_tensor = torch.Tensor(X_test).type(torch.FloatTensor)
        y_train_tensor = torch.Tensor(y_train).type(torch.LongTensor)
        y_test_tensor = torch.Tensor(y_test).type(torch.LongTensor)

        trainset = TensorDataset(X_train_tensor, y_train_tensor)
        testset = TensorDataset(X_test_tensor, y_test_tensor)

    # Adult数据集加载
    elif (data_name == 'adult'):
        file_path = "./data/adult/"
        data1 = pd.read_csv(file_path + 'adult.data', header=None)
        data2 = pd.read_csv(file_path + 'adult.test', header=None)
        data2 = data2.replace(' <=50K.', ' <=50K')
        data2 = data2.replace(' >50K.', ' >50K')
        train_num = data1.shape[0]
        data = pd.concat([data1, data2])

        # 数据预处理：字符串转数值
        data = np.array(data, dtype=str)
        labels = data[:, 14]
        le = LabelEncoder()
        le.fit(labels)
        labels = le.transform(labels)
        data = data[:, :-1]

        categorical_features = [1, 3, 5, 6, 7, 8, 9, 13]
        for feature in categorical_features:
            le = LabelEncoder()
            le.fit(data[:, feature])
            data[:, feature] = le.transform(data[:, feature])
        data = data.astype(float)

        # 数值特征归一化
        n_features = data.shape[1]
        numerical_features = list(set(range(n_features)).difference(set(categorical_features)))
        for feature in numerical_features:
            scaler = MinMaxScaler()
            sacled_data = scaler.fit_transform(data[:, feature].reshape(-1, 1))
            data[:, feature] = sacled_data.reshape(-1)

        # 类别特征独热编码
        oh_encoder = ColumnTransformer(
            [('oh_enc', OneHotEncoder(sparse=False), categorical_features), ],
            remainder='passthrough')
        oh_data = oh_encoder.fit_transform(data)

        xx = oh_data
        yy = labels
        xx = preprocessing.scale(xx)
        yy = np.array(yy)

        xx = torch.Tensor(xx).type(torch.FloatTensor)
        yy = torch.Tensor(yy).type(torch.LongTensor)
        xx_train = xx[0:data1.shape[0], :]
        xx_test = xx[data1.shape[0]:, :]
        yy_train = yy[0:data1.shape[0]]
        yy_test = yy[data1.shape[0]:]

        trainset = TensorDataset(xx_train, yy_train)
        testset = TensorDataset(xx_test, yy_test)

    return trainset, testset


# 自定义数据集类（兼容adult/purchase数据集）
class Array2Dataset(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform

    def __getitem__(self, index):
        x = self.data[index, :]
        y = self.targets[index]
        return x, y

    def __len__(self):
        return len(self.data)