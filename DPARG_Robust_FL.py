'''
DPARG(Innovation）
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
from classification_attack_module import ByzantineAttacker, AttackConfig
from typing import List
import os
from node2vec import Node2Vec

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



# 设置全局随机种子（使成果能复现）
random.seed(Config.SEED)
np.random.seed(Config.SEED)
torch.manual_seed(Config.SEED)


# 数据加载与非IID划分
class DataHandler:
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
    def dirichlet_split(dataset, num_clients: int, alpha: float) -> List[List[int]]:
        labels = np.array([dataset[i][1] for i in range(len(dataset))])
        num_classes = len(np.unique(labels))
        client_indices = [[] for _ in range(num_clients)]
        for class_idx in range(num_classes):
            class_indices = np.where(labels == class_idx)[0]
            np.random.shuffle(class_indices)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
            splits = np.split(class_indices, proportions)
            for client_idx, split in enumerate(splits):
                client_indices[client_idx].extend(split.tolist())

        return client_indices


# 动态网络拓扑管理
class TopologyManager:
    def __init__(self):
        self.current_topology = self.generate_topology()
        self.prev_topology = self.current_topology
        self.round_counter = 0

    def generate_topology(self, topology_type='small_world') -> nx.Graph:
        if topology_type == 'small_world':
            while True:
                graph = nx.watts_strogatz_graph(
                    n=Config.NUM_CLIENTS, k=4, p=0.3, seed=Config.SEED
                )
                if nx.is_connected(graph):
                    return graph
        elif topology_type == 'ring':
            return nx.cycle_graph(Config.NUM_CLIENTS)
        elif topology_type == 'complete':
            return nx.complete_graph(Config.NUM_CLIENTS)
        else:
            raise ValueError("Unknown topology type")

    def update(self):
        if self.round_counter % Config.TOPOLOGY_UPDATE_INTERVAL == 0:
            self.prev_topology = self.current_topology
            self.current_topology = self.generate_topology()
        self.round_counter += 1


# 客户端定义
class Client:
    def __init__(self, client_id: int, indices: List[int], dataset, dataset_name: str,  system, is_malicious=False,
                 attack_type=None):
        self.id = client_id#客户端的唯一标识符
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model(dataset_name).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.01)
        self.criterion = nn.CrossEntropyLoss()
        self.loader = DataLoader(Subset(dataset, indices), batch_size=Config.BATCH_SIZE, shuffle=True,drop_last=True)
        #从完整的数据集中选取 indices 所指定的样本，组成该客户端的本地数据集
        self.compress_indices = self._generate_compress_indices()
        #生成用于参数压缩的索引，并将其赋值给 self.compress_indices 属性
        self.is_malicious = is_malicious
        #将传入的 is_malicious 赋值给实例的 is_malicious 属性，用于标识该客户端是否为恶意客户端。
        self.attacker = ByzantineAttacker(attack_type, self.device) if is_malicious else None
        #如果 is_malicious 为 True，则创建一个 ByzantineAttacker 类的实例，用于执行攻击操作
        self.model_history = []  # 用于记录模型参数历史
        self.round_idx = 0
        self.attack_type = attack_type
        self.system = system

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

    def _generate_compress_indices(self):
        params = torch.cat([p.data.view(-1) for p in self.model.parameters()])
        num_params = len(params)
        num_selected = int(num_params * Config.COMPRESSION_RATIO)
        return np.random.choice(num_params, size=num_selected, replace=False)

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
        self.model_history.append(self.get_model_params())
        if len(self.model_history) > 3:
            self.model_history.pop(0)
        self.round_idx += 1

    def apply_attack(self, benign_models):
        if self.is_malicious and self.attacker and random.random() < Config.ATTACK_PROBABILITY:
            self.attacker.apply_model_attack(self.model, benign_models)


    def get_model_params(self):
        return [p.data.clone() for p in self.model.parameters()]


def calculate_parameter_change_history(client, round_idx):
    model_history = client.model_history
    if len(model_history) < 2 or round_idx < 1:
        return None, None
    # 获取上一轮的参数
    prev_params = model_history[round_idx - 1]
    # 获取本轮的参数
    current_params = model_history[round_idx]
    # 将上一轮参数展平为一维张量
    flat_prev_params = torch.cat([p.view(-1) for p in prev_params]).cpu().detach()
    # 将本轮参数展平为一维张量
    flat_current_params = torch.cat([p.view(-1) for p in current_params]).cpu().detach()

    return flat_current_params, flat_prev_params

def build_graph(clients):
    G = nx.Graph()
    # 获取当前的拓扑结构
    topology = clients[0].system.topology_mgr.prev_topology
    for node in topology.nodes:
        G.add_node(node)
    for edge in topology.edges:
        G.add_edge(*edge)
    return G
def calculate_node_embeddings(G):
    # 初始化 Node2Vec 模型
    node2vec = Node2Vec(G, dimensions=64, walk_length=30, num_walks=200, workers=4,quiet=True)
    # 训练 Node2Vec 模型
    model = node2vec.fit(window=10, min_count=1, batch_words=4)
    # 获取每个节点的嵌入向量
    node_embeddings = {node: model.wv[str(node)] for node in G.nodes()}
    return node_embeddings

def calculate_embedding_similarity(node_embeddings, client, neighbor_client):
    client_embedding = node_embeddings[client.id]
    neighbor_embedding = node_embeddings[neighbor_client.id]
    # 计算余弦相似度
    similarity = np.dot(client_embedding, neighbor_embedding) / (np.linalg.norm(client_embedding) * np.linalg.norm(neighbor_embedding))
    return similarity

# 判断节点是否接受邻居的模型参数
def should_accept_model(client, neighbor_client, node_embeddings):
    # 如果当前客户端的训练轮数多于邻居客户端，不接受其模型参数
    # if client.round_idx > neighbor_client.round_idx:
    #     return 0.0

    # 获取系统中的所有客户端
    clients = client.system.clients

    # 计算节点嵌入向量的相似度
    embedding_similarity = calculate_embedding_similarity(node_embeddings, client, neighbor_client)
    #print("embedding_similarity", embedding_similarity)
    model_history_length = len(client.model_history)
    min_round = min(model_history_length - 1, min(client.round_idx, neighbor_client.round_idx) - 1)
    if min_round < 1:
        return 1.0

    # 获取当前客户端和邻居客户端近几轮的模型参数
    client_current_params, client_prev_params = calculate_parameter_change_history(client, min_round)
    neighbor_current_params, neighbor_prev_params = calculate_parameter_change_history(neighbor_client, min_round)
    param_current_similarity = 0
    param_prev_similarity = 0
    if len(client_current_params) > 0 and len(neighbor_current_params) > 0:
        # 计算近几轮模型参数的余弦相似度
        param_current_similarity = np.linalg.norm(client_current_params-neighbor_current_params)
        #print("param_current_similarity", param_current_similarity)
    if len(client_prev_params) > 0 and len(neighbor_prev_params) > 0:
        param_prev_similarity = np.linalg.norm(client_prev_params-neighbor_prev_params)
        # 综合节点嵌入相似度和参数相似度
        #print("param_prev_similarity", param_prev_similarity)
        combined_similarity = (param_current_similarity-param_prev_similarity)*embedding_similarity
    # 确保接受比例在 0 到 1 之间
    if combined_similarity < 0:
        return -combined_similarity/3
    else:
        acceptance_ratio = combined_similarity
        return acceptance_ratio


# 去中心化联邦学习系统
class DecentralizedFLSystem:
    def __init__(self, dataset_name: str, topology_type: str, num_clients: int, attack_type: str, training_mode: str):
        self.dataset_name = dataset_name
        self.dataset = DataHandler.load_data(dataset_name)
        self.topology_mgr = TopologyManager()
        self.topology_type = topology_type
        Config.NUM_CLIENTS = num_clients
        self.attack_type = attack_type
        self.training_mode = training_mode
        self.clients = self._init_clients()
        self.global_model = copy.deepcopy(self.clients[0].model)
        self.node_embeddings = None
        self.metrics = {'communication': [], 'accuracy': [], 'max_test_error': [], 'attack_success_rate': [],
                        'computation_cost': [], 'consistency_error': [],'convergence_stability': []}

    def _init_clients(self) -> List[Client]:
        indices = DataHandler.dirichlet_split(self.dataset, Config.NUM_CLIENTS, Config.DIRICHLET_ALPHA)
        num_malicious = int(Config.NUM_CLIENTS * 0.3)
        self.malicious_ids = set(random.sample(range(Config.NUM_CLIENTS), num_malicious))
        return [Client(i, idx, self.dataset, self.dataset_name,self, is_malicious=(i in self.malicious_ids),
                       attack_type=self.attack_type)
                for i, idx in enumerate(indices)]

    def update_global_model(self):
        """ 从所有客户端模型中聚合得到全局模型 """
        with torch.no_grad():
            global_params = [torch.zeros_like(p.data) for p in self.clients[0].model.parameters()]#为全局模型的每个参数都创建一个对应的全零张量
            for client in self.clients:
                for gp, cp in zip(global_params, client.model.parameters()):#将全局模型的参数 gp 和当前客户端模型的参数 cp 一一对应起来
                    gp += cp.data#把当前客户端模型的参数值 cp.data 累加到全局模型对应的参数 gp 上
            for gp in global_params:
                gp /= len(self.clients)#所有客户端对应参数的平均值
            for p, gp in zip(self.global_model.parameters(), global_params):#将全局模型的实际参数 p 和之前计算得到的平均参数 gp 一一对应起来
                p.data.copy_(gp)

    def _evaluate(self) -> float:
        """ 基于客户端本地模型进行评估 """
        test_dataset = DataHandler.load_data(self.dataset_name, train=False)
        loader = DataLoader(test_dataset, batch_size=256)
        total_correct = 0
        total_samples = 0
        normal_clients = [client for client in self.clients if not client.is_malicious]
        for client in normal_clients:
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
            params = client.get_model_params()
            for p in params:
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
            model = copy.deepcopy(self.global_model)#使用 copy.deepcopy 对全局模型 self.global_model 进行深拷贝，得到一个新的模型对象 model，避免修改原始模型
            model.eval()#评估模式

            # 根据数据集类型生成触发器
            trigger_images = self.generate_backdoor_trigger(self.dataset_name, model.device)

            with torch.no_grad():
                outputs = model(trigger_images).cpu()
                preds = outputs.argmax(1)#模型的输出在维度 1 上取最大值的索引，得到预测的类别标签 preds
                success_rate = (preds == AttackConfig.BACKDOOR_TARGET_LABEL).float().mean().item()
                #比较预测标签 preds 和后门攻击的目标标签 AttackConfig.BACKDOOR_TARGET_LABEL，得到一个布尔张量，其中 True 表示预测正确，False 表示预测错误
                #将布尔张量转换为浮点型张量，然后计算平均值，得到后门攻击的成功率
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
        consistency_errors = []
        # 筛选出非恶意客户端
        non_malicious_clients = [client for client in self.clients if not client.is_malicious]
        for client in non_malicious_clients:
            neighbor_params_list = []
            try:
                neighbors = list(self.topology_mgr.current_topology.neighbors(client.id))
                for neighbor_id in neighbors:
                    if neighbor_id < len(self.clients) and not self.clients[neighbor_id].is_malicious:
                        neighbor_client = self.clients[neighbor_id]
                        neighbor_params = torch.cat(
                            [p.data.view(-1).to(client.device) for p in neighbor_client.model.parameters()])
                        neighbor_params_list.append(neighbor_params)
            except Exception as e:
                print(f"Error getting neighbors for client {client.id}: {e}")
                continue
            if neighbor_params_list:
                client_params = torch.cat([p.data.view(-1).to(client.device) for p in client.model.parameters()])
                mean_neighbor_params = torch.mean(torch.stack(neighbor_params_list), dim=0)
                consistency_error = torch.norm(client_params - mean_neighbor_params).item()
                consistency_errors.append(consistency_error)
        if consistency_errors:
            return np.mean(consistency_errors)
        return 0.0

    def _bidirectional_aggregate(self,client: Client, neighbor_clients):
        local_params = client.get_model_params()
        neighbor_params_list = [neighbor.get_model_params() for neighbor in neighbor_clients]

        # 每个邻居节点向当前节点发送参数并聚合
        # 这里调用 _aggregate_params 方法，传入当前客户端、本地参数、邻居参数列表以及邻居客户端列表
        # 以进行参数聚合，考虑了本地模型和邻居模型按照 ALPHA 系数的加权，以及根据相似度的接纳比例
        aggregated_params = self._aggregate_params(client, local_params, neighbor_params_list, neighbor_clients,self.node_embeddings)
        with torch.no_grad():
            for p, ap in zip(client.model.parameters(), aggregated_params):
                p.data.copy_(ap)

        # 当前节点向每个邻居节点发送更新后的参数并让邻居节点聚合
        for neighbor in neighbor_clients:
            neighbor_local_params = neighbor.get_model_params()
            # 同样调用 _aggregate_params 方法，只是这里是邻居客户端作为主体，传入邻居本地参数和当前客户端的参数
            neighbor_aggregated_params = self._aggregate_params(neighbor, neighbor_local_params, [local_params], [client],self.node_embeddings)
            with torch.no_grad():
                for p, ap in zip(neighbor.model.parameters(), neighbor_aggregated_params):
                    p.data.copy_(ap)

    # 鲁棒聚合
    def _aggregate_params(self, client, local_params, neighbor_params_list, neighbor_clients, node_embeddings):

        def calculate_distance(client, neighbor_client):
            return should_accept_model(client, neighbor_client, node_embeddings)

        distances = []
        all_clients = [client] + neighbor_clients
        all_params = [local_params] + neighbor_params_list
        for i, current_client in enumerate(all_clients):
            dist_sum = 0
            for j, other_client in enumerate(all_clients):
                if i != j:
                    dist_sum += calculate_distance(current_client, other_client)
            distances.append(dist_sum)

        k = max(1, int(0.5 * len(all_params)))
        # print(k)
        k_nearest_indices = np.argsort(distances)[:k]
        k_nearest_params = [all_params[i] for i in k_nearest_indices]

        # 对选中的 `k` 个模型进行加权平均
        avg_params = []
        for i in range(len(local_params)):  # 假设每个模型的参数数量一致
            avg = torch.mean(torch.stack([kp[i] for kp in k_nearest_params]), dim=0)  # 计算平均
            avg_params.append(avg)

        return avg_params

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
        for round_idx in range(Config.ROUNDS):
            start_time = time.time()
            self.topology_mgr.update()
            current_topology = self.topology_mgr.current_topology

            # 仅在拓扑更新时计算图和嵌入
            if round_idx % Config.TOPOLOGY_UPDATE_INTERVAL == 0:
                G = build_graph(self.clients)
                self.node_embeddings = calculate_node_embeddings(G)

            if self.training_mode == 'asynchronous':
                client_indices = list(range(Config.NUM_CLIENTS))
                random.shuffle(client_indices)
                for idx in client_indices[:int(Config.NUM_CLIENTS * 0.2)]:
                    self.clients[idx].train()

            else:
                for client in self.clients:
                    client.train()

                    # 双向聚合
            for idx, client in enumerate(self.clients):
                neighbors = list(current_topology.neighbors(idx))
                neighbor_clients = [self.clients[n] for n in neighbors]
                self._bidirectional_aggregate(client, neighbor_clients)

            #self.update_global_model()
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
        df.to_csv('training_metrics.csv', index_label='Round')
        print("Metrics saved to training_metrics3.csv")
if __name__ == "__main__":
    dataset_name = input("Enter dataset (CIFAR10, MNIST): ")
    num_clients = int(input("Enter number of clients (20, 50, 100): "))
    topology_type = input("Enter topology (small_world, ring, complete): ")
    attack_type = input(f"Choose attack type ({', '.join(Config.ATTACK_TYPES)}): ")
    if not attack_type:
        attack_type = None
    training_mode = input("Choose training mode (synchronous/asynchronous): ")

    system = DecentralizedFLSystem(dataset_name, topology_type, num_clients, attack_type, training_mode)
    system.run()
