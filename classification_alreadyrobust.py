'''
三种鲁棒聚合方法
'''
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import networkx as nx
import random
import copy
import time
import matplotlib.pyplot as plt
from typing import List
from torchvision import datasets
from classification_attack_module import ByzantineAttacker,AttackConfig
import os
# 全局配置参数
class Config:
    SEED = 42
    NUM_CLIENTS = 20  # 默认节点数为100，手动输入时可以选择
    BATCH_SIZE = 32  # 每个客户端在本地训练时使用的批量大小。
    ROUNDS = 200  # 固定全局训练轮数为200轮
    LOCAL_EPOCHS = 2  # 每个客户端在每轮中进行的本地训练周期数。
    TOPOLOGY_UPDATE_INTERVAL = 10  # 每5轮更新拓扑
    DIRICHLET_ALPHA = 0.7  # 非IID程度控制
    COMPRESSION_RATIO = 1.0  # 通信压缩比例（也就是只传输部分参数）
    ALPHA = 0.7  # 在模型聚合时，本地模型和邻居模型参数的加权平均系数。
    ATTACK_PROBABILITY = 0.3
    ATTACK_TYPES = ['label_flipping', 'feature_attack', 'gaussian_attack', 'krum_attack', 'trim_attack',
                    'backdoor_attack', 'adaptive_attack']
    TRAINING_MODE ='synchronous'  #'synchronous' or 'asynchronous' for mode of training


# 设置全局随机种子（使成果能复现）
random.seed(Config.SEED)
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)


# 数据加载与非IID划分
class DataHandler:  # 处理和加载数据
    @staticmethod
    def load_data(dataset_name: str, train=True):
        if dataset_name == "CIFAR10":
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
            ])
        elif dataset_name == "MNIST":
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])

        if dataset_name == "CIFAR10":
            data_path = './data/cifar-10-python.tar.gz'
            if not os.path.exists(data_path):
                return torchvision.datasets.CIFAR10(root='./data', train=train, download=True, transform=transform)
            else:
                return torchvision.datasets.CIFAR10(root='./data', train=train, download=False, transform=transform)

        elif dataset_name == "MNIST":
            return torchvision.datasets.MNIST(root='./data', train=train, download=True, transform=transform)

        else:
            raise ValueError(f"Dataset {dataset_name} is not supported.")

    @staticmethod
    def dirichlet_split(dataset, num_clients: int, alpha: float) -> List[List[int]]:  # 该函数返回一个列表，其中每个元素表示一个客户端分配到的样本索引。
        """ 基于Dirichlet分布的非IID划分 """
        labels = np.array([dataset[i][1] for i in range(len(dataset))])  # 提取样本标签dataset[i][1] 是数据集中的标签部分
        num_classes = len(np.unique(labels))  # 计算某个节点数据集中的类别数量
        client_indices = [[] for _ in range(num_clients)]  # 存储每个客户端分配到的样本索引
        # client_indices 是一个列表，包含 num_clients 个子列表，每个子列表将存储一个客户端的样本索引。
        # 对每个类别进行划分
        for class_idx in range(num_classes):  # 遍历数据集中所有的类别
            class_indices = np.where(labels == class_idx)[0]  # 返回 labels 中所有等于 class_idx 的样本的索引。
            np.random.shuffle(class_indices)  # 打乱样本索引

            # 根据Dirichlet分布划分到客户端
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))  # np.repeat(alpha, num_clients)创建一个包含 num_clients 个相同值 alpha 的数组，这个数组表示每个客户端的权重
            # 生成一个 Dirichlet 分布，该分布的结果是一个包含 num_clients 个数值的数组，表示每个客户端将获得当前类别数据集的比例。
            proportions = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]  # 计算每个客户端的数据量
            splits = np.split(class_indices, proportions)  # 根据上一步计算出的比例，将当前类别的样本索引 class_indices 分割成多个子数组，每个子数组对应一个客户端分配的样本。

            for client_idx, split in enumerate(splits):
                client_indices[client_idx].extend(split.tolist())  # 将每个客户端获得的样本索引添加到 client_indices 中相应的客户端子列表里。

        return client_indices


# 动态网络拓扑管理
class TopologyManager:
    def __init__(self):
        self.current_topology = self.generate_topology()  # 初始化拓扑，调用 generate_topology 方法生成初始的网络拓扑。
        self.round_counter = 0  # 初始化轮数计数器为 0，用于记录当前的训练轮数

    def generate_topology(self, topology_type='small_world') -> nx.Graph:
        """ 生成不同的网络拓扑 """
        if topology_type =='small_world':
            # 小世界网络（Watts-Strogatz模型）
            while True:
                # 使用 networkx 库中的 watts_strogatz_graph 方法生成小世界网络
                graph = nx.watts_strogatz_graph(
                    n=Config.NUM_CLIENTS,  # 客户端（节点）数量
                    k=4,  # 初始邻居数量
                    p=0.3,  # 重连概率
                    seed=Config.SEED  # 设置随机种子，使得每次运行时生成的拓扑保持一致。
                )
                if nx.is_connected(graph):  # 检查生成的网络是否连通
                    return graph  # 检查生成的图是否是连通的。只有连通的图才是有效的拓扑
        elif topology_type == 'ring':
            return nx.cycle_graph(Config.NUM_CLIENTS)  # 环形拓扑
        elif topology_type == 'complete':
            return nx.complete_graph(Config.NUM_CLIENTS)  # 完全图拓扑
        else:
            raise ValueError("Unknown topology type")

    def update(self):
        """ 按间隔更新拓扑 """
        if self.round_counter % Config.TOPOLOGY_UPDATE_INTERVAL == 0:  # 检查当前的训练轮数是否达到了更新拓扑的间隔
            self.current_topology = self.generate_topology()  # 调用 generate_topology 方法重新生成拓扑，并更新 self.current_topology
        self.round_counter += 1


# 客户端定义
class Client:
    def __init__(self, client_id: int, indices: List[int], dataset, dataset_name: str, is_malicious=False,
                 attack_type=None):
        self.id = client_id#客户端的唯一标识符
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model(dataset_name).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()
        self.loader = DataLoader(Subset(dataset, indices), batch_size=Config.BATCH_SIZE, shuffle=True,drop_last=True)
        #从完整的数据集中选取 indices 所指定的样本，组成该客户端的本地数据集
        #self.compress_indices = self._generate_compress_indices()
        #生成用于参数压缩的索引，并将其赋值给 self.compress_indices 属性
        self.is_malicious = is_malicious
        #将传入的 is_malicious 赋值给实例的 is_malicious 属性，用于标识该客户端是否为恶意客户端。
        self.attacker = ByzantineAttacker(attack_type, self.device) if is_malicious else None
        #如果 is_malicious 为 True，则创建一个 ByzantineAttacker 类的实例，用于执行攻击操作
        self.attack_type = attack_type

    def _build_model(self, dataset_name):
        if dataset_name == "MNIST":
            model = models.resnet18(weights=None)  # pretrained=True 表示使用预训练的权重pretrained=True
            # 对于MNIST数据集（1通道），修改模型的输入层为1通道
            model.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        else:
            # 对于CIFAR10等数据集（3通道），保持默认的3通道
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            model.conv1 = nn.Conv2d(3, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)

            # 修改最后的全连接层输出为类别数
        num_classes = 10  # 对于MNIST和CIFAR10，类别数都是10
        model.fc = nn.Linear(model.fc.in_features, num_classes)  # 替换 resnet18 模型的全连接层（fc），将其输出维度调整为 num_classes
        return model.to(self.device)

    # def _generate_compress_indices(self):
    #     params = torch.cat([p.data.view(-1) for p in self.model.parameters()])
    #     num_params = len(params)
    #     num_selected = int(num_params * Config.COMPRESSION_RATIO)
    #     return np.random.choice(num_params, size=num_selected, replace=False)

    def train(self):
        self.model.train()
        for _ in range(Config.LOCAL_EPOCHS):
            for images, labels in self.loader:
                images, labels = images.to(self.device), labels.to(self.device)
                if self.is_malicious and self.attacker and random.random() < Config.ATTACK_PROBABILITY:
                    if self.attacker.attack_type in ['label_flipping', 'feature_attack']:
                        images, labels = self.attacker.apply_data_attack(images, labels)
                    elif self.attacker.attack_type in ['gaussian_attack', 'krum_attack', 'trim_attack',
                                                       'adaptive_attack']:
                        self.attacker.apply_model_attack(self.model, [self.model])
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

    def apply_attack(self, benign_models):
        if self.is_malicious and self.attacker and random.random() < Config.ATTACK_PROBABILITY:
            self.attacker.apply_model_attack(self.model, benign_models)

    # def compress(self):
    #     params = torch.cat([p.data.view(-1) for p in self.model.parameters()])
    #     return {'values': params[self.compress_indices].cpu().numpy(), 'indices': self.compress_indices}
    #
    # def decompress(self, compressed):
    #     params = torch.cat([p.data.view(-1) for p in self.model.parameters()])
    #     params[compressed['indices']] = torch.tensor(compressed['values'], device=self.device)
    #     ptr = 0
    #     for p in self.model.parameters():
    #         size = p.numel()
    #         p.data.copy_(params[ptr:ptr + size].view(p.shape))
    #         ptr += size


# 去中心化联邦学习系统
class DecentralizedFLSystem:
    def __init__(self, dataset_name: str, topology_type: str, num_clients: int, attack_type: str, training_mode: str,
                 aggregation_method: str):
        self.dataset_name = dataset_name
        self.dataset = DataHandler.load_data(dataset_name)  # 调用 DataHandler 类的 load_data 方法加载数据集
        self.topology_mgr = TopologyManager()  # 创建一个 TopologyManager 对象，用于管理和更新网络拓扑结构。
        self.topology_type = topology_type  # 将 topology_type 参数保存为系统的拓扑类型
        Config.NUM_CLIENTS = num_clients  # 动态选择客户端数
        self.attack_type = attack_type  # 手动选择攻击类型
        self.training_mode = training_mode  # 保存 training_mode 参数，指定是使用同步训练（synchronous）还是异步训练（asynchronous）
        self.aggregation_method = aggregation_method  # 新增：保存选择的聚合方法
        self.clients = self._init_clients()  # 初始化客户端列表。每个客户端会根据数据集进行本地训练。
        self.global_model = copy.deepcopy(self.clients[0].model)  # 初始化全局模型
        self.metrics = {
            'communication': [],  # 通信成本
            'accuracy': [],  # 模型准确率
            'max_test_error': [],  # 最大测试错误率
            'attack_success_rate': [],  # 攻击成功率
            'computation_cost': [],  # 计算成本（训练时间）
            'consistency_error': [],  # 一致性误差
            'convergence_stability': []
        }

    def _init_clients(self) -> List[Client]:
        indices = DataHandler.dirichlet_split(self.dataset, Config.NUM_CLIENTS, Config.DIRICHLET_ALPHA)
        num_malicious = int(Config.NUM_CLIENTS * 0.3)#计算恶意客户端的数量
        self.malicious_ids = set(random.sample(range(Config.NUM_CLIENTS), num_malicious))#随机恶意客户端的索引
        return [Client(i, idx, self.dataset, self.dataset_name, is_malicious=(i in self.malicious_ids),
                       attack_type=self.attack_type)
                for i, idx in enumerate(indices)]

    def _krum_aggregate_params(self, local_params, neighbor_params_list):
        def euclidean_distance(x, y):
            return sum(torch.norm(p1 - p2).item() for p1, p2 in zip(x, y))

        candidates = [local_params] + neighbor_params_list
        num_candidates = len(candidates)
        f = int(Config.NUM_CLIENTS * 0.3)
        m = max(1, num_candidates - f - 2)  # 至少保留一个

        krum_scores = []
        for i in range(num_candidates):
            distances = [
                euclidean_distance(candidates[i], candidates[j])
                for j in range(num_candidates) if j != i
            ]
            distances.sort()
            krum_scores.append((i, sum(distances[:m])))  # 最小m个距离之和

        # 选取得分最小的那个参数作为结果
        best_idx = min(krum_scores, key=lambda x: x[1])[0]
        return candidates[best_idx]

    def _ubar_aggregate_params(self, local_params, neighbor_params_list):
        def cosine_similarity(x, y):
            x_flat = torch.cat([p.view(-1) for p in x])
            y_flat = torch.cat([p.view(-1) for p in y])
            return torch.nn.functional.cosine_similarity(x_flat, y_flat, dim=0).item()

        all_params = [local_params] + neighbor_params_list
        sim_scores = [cosine_similarity(local_params, params) for params in all_params]

        # 不一致度为 1 - 相似度，防止负值
        inconsistencies = [1 - max(s, 0) for s in sim_scores]
        weights = np.array([1 / (inc + 1e-6) for inc in inconsistencies])
        weights = weights / np.sum(weights)

        # 加权平均
        weighted_params = []
        for i in range(len(local_params)):
            weighted = sum(w * all_params[j][i] for j, w in enumerate(weights))
            weighted_params.append(weighted)
        return weighted_params

    def _medoid_aggregate_params(self, local_params, neighbor_params_list):
        def euclidean_distance(x, y):
            return sum(torch.norm(p1 - p2).item() for p1, p2 in zip(x, y))

        # 只在邻居之间选择 medoid，排除自身参数
        distances = []
        for i, candidate in enumerate(neighbor_params_list):
            dist_sum = sum(
                euclidean_distance(candidate, other)
                for j, other in enumerate(neighbor_params_list) if i != j
            )
            distances.append(dist_sum)

        medoid_index = np.argmin(distances)
        return neighbor_params_list[medoid_index]

    def _bidirectional_aggregate(self, client: Client, neighbor_clients):
        local_params = [p.data.clone() for p in client.model.parameters()]
        neighbor_params_list = [[p.data.clone() for p in neighbor.model.parameters()] for neighbor in neighbor_clients]

        # 聚合邻居节点的参数到当前节点
        aggregated_params = self._aggregate_params(local_params, neighbor_params_list)

        # 更新当前节点的模型参数
        for p, ap in zip(client.model.parameters(), aggregated_params):
            p.data.copy_(ap)

        # 将当前节点的参数更新到邻居节点
        for neighbor in neighbor_clients:
            neighbor_aggregated_params = self._aggregate_params([p.data.clone() for p in neighbor.model.parameters()],
                                                                [local_params])
            for p, ap in zip(neighbor.model.parameters(), neighbor_aggregated_params):
                p.data.copy_(ap)

    def _aggregate_params(self, local_params, neighbor_params_list):
        if self.aggregation_method == 'krum':
            return self._krum_aggregate_params(local_params, neighbor_params_list)
        elif self.aggregation_method == 'ubar':
            return self._ubar_aggregate_params(local_params, neighbor_params_list)
        elif self.aggregation_method == 'medoid':
            return self._medoid_aggregate_params(local_params, neighbor_params_list)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")

    def update_global_model(self):
        """ 从所有客户端模型中聚合得到全局模型 """
        with torch.no_grad():
            global_params = [torch.zeros_like(p.data) for p in self.clients[0].model.parameters()]
            for client in self.clients:
                for gp, cp in zip(global_params, client.model.parameters()):
                    gp += cp.data
            for gp in global_params:
                gp /= len(self.clients)
            for p, gp in zip(self.global_model.parameters(), global_params):
                p.data.copy_(gp)

    def _evaluate(self) -> float:
        """ 基于客户端本地模型进行评估 """
        test_dataset = DataHandler.load_data(self.dataset_name, train=False)
        loader = DataLoader(test_dataset, batch_size=256)
        total_correct = 0
        total_samples = 0
        for client in self.clients:
            model = client.model
            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                for images, labels in loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    total_correct += (outputs.argmax(1) == labels).sum().item()
                    total_samples += labels.size(0)

        accuracy = total_correct / total_samples
        error_rate = 1 - accuracy
        self.metrics['max_test_error'].append(error_rate)
        return accuracy

    def calculate_communication_cost(self):
        """ 计算每轮的通信成本 """
        total_size = 0
        for client in self.clients:
            for p in client.model.parameters():
                total_size += p.numel()
        return total_size

    def calculate_computation_cost(self):
        """ 计算每轮训练的计算时间 """
        computation_time = 0
        for client in self.clients:
            start_time = time.time()
            client.train()
            computation_time += time.time() - start_time
        return computation_time

    def calculate_convergence_stability(self, window_size=5):
        """计算收敛稳定性指标（基于滑动窗口的准确率波动）"""
        accuracies = np.array(self.metrics['accuracy'])

        if len(accuracies) < window_size:
            return 0.0  # 数据不足时返回默认值
        # 计算滑动窗口内的标准差
        rolling_std = np.array([
            accuracies[max(0, i - window_size):i + 1].std()
            for i in range(len(accuracies))
        ])
        # 检测异常波动（超过历史平均波动2倍）
        avg_std = rolling_std[:window_size].mean()
        anomaly_points = np.where(rolling_std > 2 * avg_std)[0]
        return 1 / (1 + rolling_std.mean())  # 整体稳定性得分（越高越好）

    def generate_backdoor_trigger(self, dataset_name: str, device: torch.device, batch_size=100) -> torch.Tensor:
        """ 根据数据集类型生成后门触发器 """
        if dataset_name == "MNIST":
            trigger = torch.zeros((batch_size, 1, 28, 28), device=device)
            trigger[:, :, -AttackConfig.BACKDOOR_TRIGGER_SIZE:,
            -AttackConfig.BACKDOOR_TRIGGER_SIZE:] = AttackConfig.BACKDOOR_TRIGGER_VALUE#修改图像右下角区域的值
        elif dataset_name == "CIFAR10":
            trigger = torch.zeros((batch_size, 3, 32, 32), device=device)
            trigger[:, :, -AttackConfig.BACKDOOR_TRIGGER_SIZE:,
            -AttackConfig.BACKDOOR_TRIGGER_SIZE:] = AttackConfig.BACKDOOR_TRIGGER_VALUE
        elif dataset_name == "SVHN":
            trigger = torch.zeros((batch_size, 3, 32, 32), device=device)
            trigger[:, :, -AttackConfig.BACKDOOR_TRIGGER_SIZE:,
            -AttackConfig.BACKDOOR_TRIGGER_SIZE:] = AttackConfig.BACKDOOR_TRIGGER_VALUE
        else:
            raise ValueError(f"Dataset {dataset_name} is not supported for backdoor trigger generation.")
        return trigger


    def _attack_success_rate(self,
                             label_flip_drop_threshold=0.2,
                             other_attack_error_threshold=1.5,
                             other_attack_acc_drop_threshold=0.1):
        if self.attack_type == 'backdoor_attack':
            model = copy.deepcopy(self.global_model)
            model.eval()

            # 根据数据集类型生成触发器
            trigger_images = self.generate_backdoor_trigger(self.dataset_name, model.device)

            with torch.no_grad():
                outputs = model(trigger_images).cpu()
                preds = outputs.argmax(1)
                success_rate = (preds == AttackConfig.BACKDOOR_TARGET_LABEL).float().mean().item()
            return success_rate

        elif self.attack_type in ['label_flipping', 'feature_attack']:
            if len(self.metrics['accuracy']) < 4:
                return 0.0
            baseline_acc = np.mean(self.metrics['accuracy'][-4:-1])  # 计算前 5 个准确率的平均值，作为基线准确率 baseline_acc
            current_acc = self.metrics['accuracy'][-1]  # 获取当前的准确率 current_acc，即 self.metrics['accuracy'] 列表的最后一个元素
            drop_ratio = 100 * (current_acc - baseline_acc) / baseline_acc  # 计算准确率的下降比例 drop_ratio
            return max(0, min(drop_ratio, 1))  # 准确率下降超过阈值认为成功

        elif self.attack_type in ['gaussian_attack', 'krum_attack', 'trim_attack', 'adaptive_attack']:
            if len(self.metrics['accuracy']) < 4:
                return 0.0
            baseline_acc = np.mean(self.metrics['accuracy'][-4:-1])  # 计算前 5 个准确率的平均值，作为基线准确率 baseline_acc
            current_acc = self.metrics['accuracy'][-1]  # 获取当前的准确率 current_acc，即 self.metrics['accuracy'] 列表的最后一个元素
            drop_ratio = 100 * (current_acc - baseline_acc) / baseline_acc  # 计算准确率的下降比例 drop_ratio
            return max(0, min(drop_ratio, 1))  # 准确率下降超过阈值认为成功
        else:
            return 0.0

    def calculate_consistency_error(self):
        """ 计算基于邻居的模型参数一致性误差 """
        consistency_errors = []
        # 筛选出非恶意客户端
        non_malicious_clients = [client for client in self.clients if not client.is_malicious]
        # 对每个非恶意客户端计算其与邻居的模型一致性误差
        for client in non_malicious_clients:
            # 获取当前客户端的模型参数并移动到同一设备
            client_params = torch.cat([p.data.view(-1).to(client.device) for p in client.model.parameters()])
            neighbor_params_list = []

            try:
                # 获取邻居客户端的模型参数
                neighbors = list(self.topology_mgr.current_topology.neighbors(client.id))
                for neighbor_id in neighbors:
                    if neighbor_id < len(self.clients) and not self.clients[neighbor_id].is_malicious:
                        neighbor_client = self.clients[neighbor_id]
                        # 获取邻居客户端的模型参数并移动到同一设备
                        neighbor_params = torch.cat(
                            [p.data.view(-1).to(client.device) for p in neighbor_client.model.parameters()])
                        neighbor_params_list.append(neighbor_params)
            except Exception as e:
                print(f"Error getting neighbors for client {client.id}: {e}")
                continue

            # 如果有邻居，计算与邻居的平均一致性误差
            if neighbor_params_list:
                mean_neighbor_params = torch.mean(torch.stack(neighbor_params_list), dim=0)
                # 计算当前客户端与邻居的模型平均一致性
                consistency_error = torch.norm(client_params - mean_neighbor_params).item()
                consistency_errors.append(consistency_error)

        # 计算所有非恶意客户端一致性误差的平均值
        if consistency_errors:
            return np.mean(consistency_errors)
        return 0.0

    def run(self):
        if self.training_mode == 'asynchronous':
            # 在第一轮训练前，随机选择部分节点进行初始训练
            client_indices = list(range(Config.NUM_CLIENTS))
            random.shuffle(client_indices)
            selected_clients = client_indices[:int(Config.NUM_CLIENTS * 0.2)]
            for idx in selected_clients:
                random_epochs = random.randint(5, 20)
                for _ in range(random_epochs):
                    self.clients[idx].train()
        """ 主训练循环 """
        for round_idx in range(Config.ROUNDS):
            start_time = time.time()

            # 更新拓扑
            self.topology_mgr.update()
            current_topology = self.topology_mgr.current_topology

            # 训练客户端
            if self.training_mode == 'asynchronous':
                client_indices = list(range(Config.NUM_CLIENTS))
                random.shuffle(client_indices)
                for idx in client_indices[:int(Config.NUM_CLIENTS * 0.2)]:
                    self.clients[idx].train()
                for idx in client_indices[int(Config.NUM_CLIENTS * 0.2):]:
                    pass
            else:
                for client in self.clients:
                    client.train()

            # 双向聚合
            for idx, client in enumerate(self.clients):
                neighbors = list(current_topology.neighbors(idx))
                neighbor_clients = [self.clients[n] for n in neighbors]
                self._bidirectional_aggregate(client, neighbor_clients)

            # 更新全局模型
            self.update_global_model()

            # 记录指标
            accuracy = self._evaluate()
            stability = self.calculate_convergence_stability()
            self.metrics['accuracy'].append(accuracy)
            self.metrics['convergence_stability'].append(stability)
            self.metrics['attack_success_rate'].append(self._attack_success_rate())
            self.metrics['communication'].append(self.calculate_communication_cost())
            self.metrics['computation_cost'].append(self.calculate_computation_cost())
            self.metrics['consistency_error'].append(self.calculate_consistency_error())

            print(
                f"Round {round_idx + 1}/{Config.ROUNDS} | Accuracy: {accuracy:.4f} | Time: {time.time() - start_time:.1f}s")

        # 绘制折线图
        self.plot_metrics()
        self.save_metrics_to_csv()

    def plot_metrics(self):
        num_metrics = len(self.metrics)
        fig, axes = plt.subplots(num_metrics, 1, figsize=(12, 8 * num_metrics))
        for i, (key, value) in enumerate(self.metrics.items()):
            if value:
                if num_metrics == 1:
                    ax = axes
                else:
                    ax = axes[i]
                ax.plot(value, label=key)
                ax.set_title(key)
                ax.set_xlabel('Rounds')
                ax.set_ylabel('Values')
                ax.legend()
        plt.tight_layout()
        plt.show()
        plt.savefig('training_metrics.png')
    def save_metrics_to_csv(self):
        """ 将指标保存到 CSV 文件 """
        df = pd.DataFrame(self.metrics)
        df.to_csv('training_metrics2.csv', index_label='Round')
        print("Metrics saved to training_metrics.csv")

if __name__ == "__main__":
    dataset_name = input("Enter dataset (CIFAR10, MNIST): ")
    num_clients = int(input("Enter number of clients (20, 50, 100): "))
    topology_type = input("Enter topology (small_world, ring, complete): ")
    attack_type = input(f"Choose attack type ({', '.join(Config.ATTACK_TYPES)}): ")
    training_mode = input("Choose training mode (synchronous/asynchronous): ")
    aggregation_method = input("Choose aggregation method (krum/ubar/medoid): ")

    system = DecentralizedFLSystem(dataset_name, topology_type, num_clients, attack_type, training_mode,
                                       aggregation_method)
    system.run()
