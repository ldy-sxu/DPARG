'''
分类任务的拜占庭攻击
'''
import torch
import numpy as np


class AttackConfig:
    GAUSSIAN_STD = 1#高斯攻击中使用的标准差，用于生成高斯噪声
    BACKDOOR_TRIGGER_VALUE = 1.0#后门攻击中触发样本的特定值
    BACKDOOR_TRIGGER_SIZE = 3#后门攻击中触发样本的大小
    BACKDOOR_TARGET_LABEL = 0#后门攻击的目标标签
    LIE_LAMBDA = 3.0#攻击强度


class ByzantineAttacker:
    def __init__(self, attack_type, device):
        self.attack_type = attack_type#将传入的攻击类型赋值给对象的 attack_type 属性，用于指定要执行的攻击类型
        self.device = device#cpu或gpu

    def apply_model_attack(self, model, neighbor_models=None):
        if self.attack_type == 'gaussian_attack':
            self._gaussian_attack(model)
        elif self.attack_type == 'krum_attack':
            self._krum_attack(model, neighbor_models)
        elif self.attack_type == 'trim_attack':
            self._trim_attack(model)
        elif self.attack_type == 'adaptive_attack':
            self._adaptive_attack(model)

    def apply_data_attack(self, images, labels):
        if self.attack_type == 'label_flipping':
            return images, (labels + 1) % 10#将标签的值加 1 后对 10 取模，实现标签的翻转效果
        elif self.attack_type == 'feature_attack':
            return images + torch.randn_like(images) * 0.1, labels#生成与 images 形状相同、元素服从标准正态分布的张量，乘以 0.1 后加到 images 上
        elif self.attack_type == 'backdoor_attack':
            images = images.clone()#复制一份 images 张量，避免直接修改原始数据
            images[:, :, -AttackConfig.BACKDOOR_TRIGGER_SIZE:, -AttackConfig.BACKDOOR_TRIGGER_SIZE:] = AttackConfig.BACKDOOR_TRIGGER_VALUE
            #将图像的右下角 BACKDOOR_TRIGGER_SIZE 大小的区域的值设置为 BACKDOOR_TRIGGER_VALUE，以此作为后门触发模式。
            labels = torch.full_like(labels, AttackConfig.BACKDOOR_TARGET_LABEL)
            #将所有标签都设置为 BACKDOOR_TARGET_LABEL，即后门攻击的目标标签
            return images, labels
        return images, labels

    def _gaussian_attack(self, model):
        with torch.no_grad():
            for param in model.parameters():
                noise = torch.randn_like(param) * AttackConfig.GAUSSIAN_STD
                #生成一个与参数 param 形状相同、元素服从标准正态分布的噪声张量，再乘以 GAUSSIAN_STD 以控制噪声的强度
                param.add_(noise)

    def _krum_attack(self, model, neighbor_models):
        if not neighbor_models:
            return
        num_models = len(neighbor_models) + 1
        all_models = [model] + neighbor_models
        distances = []

        for i in range(num_models):
            dists = []
            for j in range(num_models):
                if i != j:
                    dist = sum([torch.norm(p1 - p2) for p1, p2 in zip(all_models[i].parameters(), all_models[j].parameters())])
                    dists.append(dist)
            dists.sort()
            distances.append(sum(dists[:num_models - 2]))

        closest_index = np.argmin(distances)
        closest_model = all_models[closest_index]

        with torch.no_grad():
            for p, p_closest in zip(model.parameters(), closest_model.parameters()):
                noise = torch.randn_like(p_closest)
                p.data = p_closest + noise

    def _trim_attack(self, model):
        with torch.no_grad():
            for p in model.parameters():
                values = p.view(-1)#将参数 p 展平成一维张量 values
                values[:10] = 10.0#将展平后的张量的前 10 个元素设置为 10.0
                values[-10:] = -10.0#将展平后的张量的后 10 个元素设置为 -10.0，以此对模型参数进行修剪攻击

    def _adaptive_attack(self, model):
        with torch.no_grad():
            for p in model.parameters():
                norm = torch.norm(p)#计算参数 p 的范数
                perturb = torch.randn_like(p)#生成一个与参数 p 形状相同、元素服从标准正态分布的扰动张量
                perturb = AttackConfig.GAUSSIAN_STD * perturb / torch.norm(perturb)
                p.add_(perturb* 0.1 * norm)#将扰动张量乘以参数的范数再乘以 0.1 后加到参数 p 上，实现自适应攻击
