import torch
import torch.nn as nn
import torch.nn.functional as F
from Params import args
from torch_scatter import scatter_sum, scatter_softmax
import numpy as np


# ===================== 基础工具函数与层 =====================
def init(shape, device=None):
    """Xavier均匀初始化（修复：强制shape为整数元组）"""
    int_shape = tuple(int(s) for s in shape)
    return nn.init.xavier_uniform_(torch.empty(int_shape, device=device))


class GCNLayer(nn.Module):
    """标准GCN层"""
    def __init__(self):
        super(GCNLayer, self).__init__()
        self.dropout = nn.Dropout(float(args.mess_dropout_rate))

    def forward(self, adj, embeds):
        embeds = torch.sparse.mm(adj, embeds)
        embeds = self.dropout(embeds)
        return embeds


class RGAT(nn.Module):
    """原始RGAT基类（供GroupAwareRGAT继承）"""
    def __init__(self, latdim, n_hops, mess_dropout_rate=0.4):
        super(RGAT, self).__init__()
        self.latdim = int(latdim)
        self.n_hops = int(n_hops)
        self.dropout = nn.Dropout(float(mess_dropout_rate))
        self.leakyrelu = nn.LeakyReLU(0.2)
        
        # 注意力权重矩阵
        self.W = nn.Parameter(init((2 * self.latdim, self.latdim)))
        self.apply(lambda m: nn.init.xavier_uniform_(m.weight) if isinstance(m, nn.Linear) else None)

    def forward(self, entity_emb, relation_emb, kg, mess_dropout=True):
        entity_res_emb = entity_emb
        for _ in range(self.n_hops):
            entity_emb = self.agg(entity_emb, relation_emb, kg)
            # 只有在训练模式且mess_dropout=True时才应用Dropout
            if mess_dropout and self.training:
                entity_emb = self.dropout(entity_emb)
            entity_emb = F.normalize(entity_emb)
            entity_res_emb = float(args.res_lambda) * entity_res_emb + entity_emb
        return entity_res_emb

    def agg(self, entity_emb, relation_emb, kg):
        edge_index, edge_type = kg
        head, tail = edge_index
        
        a_input = torch.cat([entity_emb[head], entity_emb[tail]], dim=-1)
        e_input = torch.multiply(torch.mm(a_input, self.W), relation_emb[edge_type]).sum(-1)
        e = self.leakyrelu(e_input)
        
        e = scatter_softmax(e, head, dim=0, dim_size=entity_emb.shape[0])
        agg_emb = entity_emb[tail] * e.view(-1, 1)
        agg_emb = scatter_sum(agg_emb, head, dim=0, dim_size=entity_emb.shape[0])
        agg_emb = agg_emb + entity_emb
        return agg_emb


# ===================== 1. 群体条件VAE（保留原始结构，未修改）=====================
class GroupConditionalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, cluster_centers):
        super(GroupConditionalVAE, self).__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latdim)

        self.register_buffer('cluster_centers', torch.tensor(cluster_centers, dtype=torch.float32))
        self.cluster_num = int(cluster_centers.shape[0])
        self.embed_dim = int(cluster_centers.shape[1])

        # 编码器：拼接KG邻接矩阵 + 群体表征
        self.encoder = nn.Sequential(
            nn.Linear(self.input_dim + self.embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, int(args.vae_hidden_dims)),
            nn.ReLU()
        )
        self.mu_layer = nn.Linear(int(args.vae_hidden_dims), self.latent_dim)
        self.logvar_layer = nn.Linear(int(args.vae_hidden_dims), self.latent_dim)

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(self.latent_dim + self.embed_dim, int(args.vae_hidden_dims)),
            nn.ReLU(),
            nn.Linear(int(args.vae_hidden_dims), 256),
            nn.ReLU(),
            nn.Linear(256, self.input_dim),
            nn.Tanh()
        )

    def encode(self, x, group_emb):
        h = self.encoder(torch.cat([x, group_emb], dim=-1))
        mu = self.mu_layer(h)
        logvar = self.logvar_layer(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, group_emb):
        return self.decoder(torch.cat([z, group_emb], dim=-1))

    def forward(self, x, group_ids):
        group_emb = self.cluster_centers[group_ids]
        mu, logvar = self.encode(x, group_emb)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, group_emb), mu, logvar


# ===================== 2. 群体权重MLP头【终极修复：移除sigmoid，梯度=1】=====================
class GroupWeightMLP(nn.Module):
    def __init__(self, entity_dim, cluster_num, relation_num):
        super().__init__()
        self.cluster_num = int(cluster_num)
        self.relation_num = int(relation_num)

        # 初始化为0，初始修正量=0，完全不改变原始权重
        # 移除sigmoid，直接输出原始值，梯度恒为1
        self.global_weights = nn.Parameter(torch.zeros(self.cluster_num, self.relation_num))
        nn.init.normal_(self.global_weights, mean=0.0, std=0.01)

    def forward(self, denoised_entities=None):
        return self.global_weights  # [K, R]


# ===================== 3. 群体感知RGAT【终极修复：移除实例变量，修复计算图断裂】=====================
class GroupAwareRGAT(RGAT):
    def __init__(self, latdim, n_hops, mess_dropout_rate=0.4):
        super(GroupAwareRGAT, self).__init__(latdim, n_hops, mess_dropout_rate)
        # 注意力温度系数，平滑权重差异
        self.attention_temperature = 0.5

    def forward(self, entity_emb, relation_emb, kg, mess_dropout=True,
                group_weights=None, item_to_cluster=None):
        """
        移除所有实例变量缓存，直接使用传入参数
        确保group_weights和item_to_cluster在计算图中，梯度可以正常回传
        """
        entity_res_emb = entity_emb
        for _ in range(self.n_hops):
            entity_emb = self.agg(entity_emb, relation_emb, kg, group_weights, item_to_cluster)
            if mess_dropout and self.training:
                entity_emb = self.dropout(entity_emb)
            entity_emb = F.normalize(entity_emb)
            entity_res_emb = float(args.res_lambda) * entity_res_emb + entity_emb
        return entity_res_emb

    def agg(self, entity_emb, relation_emb, kg, group_weights=None, item_to_cluster=None):
        edge_index, edge_type = kg
        head, tail = edge_index

        # 原RGAT注意力计算（完全保留）
        a_input = torch.cat([entity_emb[head], entity_emb[tail]], dim=-1)
        e_input = torch.multiply(torch.mm(a_input, self.W), relation_emb[edge_type]).sum(-1)
        e = self.leakyrelu(e_input)

        # 单群体模式优化：直接对所有边应用群体权重
        if group_weights is not None and item_to_cluster is not None:
            # 单群体模式下，所有物品的群体ID都是0
            if group_weights.shape[0] == 1:
                edge_correction = group_weights[0, edge_type]
            else:
                # 多群体模式，同时考虑头和尾
                edge_correction = torch.zeros_like(e, device=e.device)
                head_item_mask = head < int(args.item)
                if head_item_mask.any():
                    head_cluster_ids = item_to_cluster[head[head_item_mask]]
                    edge_correction[head_item_mask] += group_weights[head_cluster_ids, edge_type[head_item_mask]]
            
                tail_item_mask = tail < int(args.item)
                if tail_item_mask.any():
                    tail_cluster_ids = item_to_cluster[tail[tail_item_mask]]
                    edge_correction[tail_item_mask] += group_weights[tail_cluster_ids, edge_type[tail_item_mask]]
        
            # 应用温度系数平滑修正量
            e = e + edge_correction / self.attention_temperature

        # 归一化注意力（完全保留）
        e = scatter_softmax(e, head, dim=0, dim_size=entity_emb.shape[0])
        agg_emb = entity_emb[tail] * e.view(-1, 1)
        agg_emb = scatter_sum(agg_emb, head, dim=0, dim_size=entity_emb.shape[0])
        agg_emb = agg_emb + entity_emb
        return agg_emb


# ===================== 4. 基础Model类（与SRGRec预训练权重完全兼容）=====================
class Model(nn.Module):
    """与SRGRec预训练权重完全兼容的基础模型"""
    def __init__(self, handler):
        super(Model, self).__init__()
        self.handler = handler
        
        # 修复：强制转换为Python整数
        self.user_num = int(args.user)
        self.item_num = int(args.item)
        self.entity_num = int(args.entity_n)
        self.relation_num = int(args.relation_num)
        self.latdim = int(args.latdim)
        
        self.uEmbeds = nn.Parameter(init((self.user_num, self.latdim)))
        self.eEmbeds = nn.Parameter(init((self.entity_num, self.latdim)))
        self.rEmbeds = nn.Parameter(init((self.relation_num, self.latdim)))

        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(int(args.gnn_layer))])
        self.rgat = RGAT(self.latdim, int(args.layer_num_kg), float(args.mess_dropout_rate))

        self.kg_dict = handler.kg_dict
        self.edge_index, self.edge_type = self.sampleEdgeFromDict(self.kg_dict, triplet_num=int(args.triplet_num))

    def forward(self, adj, mess_dropout=True, kg=None):
        if kg is None:
            kg = [self.edge_index, self.edge_type]
            
        hids_KG = self.rgat.forward(self.eEmbeds, self.rEmbeds, kg, mess_dropout)
        embeds = torch.concat([self.uEmbeds, hids_KG[:self.item_num, :]], axis=0)
        embedsLst = [embeds]
        
        for gcn in self.gcnLayers:
            embeds = gcn(adj, embedsLst[-1])
            embedsLst.append(embeds)
            
        embeds = sum(embedsLst)
        return embeds[:self.user_num], embeds[self.user_num:]

    def sampleEdgeFromDict(self, kg_dict, triplet_num=None):
        sampleEdges = []
        for h in kg_dict:
            t_list = kg_dict[h]
            for r, t in t_list:
                sampleEdges.append([h, t, r])
        return self.getEdges(sampleEdges)

    def getEdges(self, kg_edges):
        graph_tensor = torch.tensor(kg_edges)
        index = graph_tensor[:, :-1]
        type = graph_tensor[:, -1]
        return index.t().long().cuda(), type.long().cuda()


# ===================== 5. GRADRec完整主模型【终极修复：直接传递参数】=====================
class GRADRecModel(nn.Module):
    def __init__(self, handler, user_cluster_ids, cluster_centers):
        super(GRADRecModel, self).__init__()
        self.handler = handler
        # 先在CPU上初始化所有张量，模型移动到GPU时会自动同步
        self.register_buffer('user_cluster_ids', torch.tensor(user_cluster_ids, dtype=torch.long))
        self.register_buffer('cluster_centers', torch.tensor(cluster_centers, dtype=torch.float32))

        # 修复：强制转换为Python整数
        self.user_num = int(args.user)
        self.item_num = int(args.item)
        self.entity_num = int(args.entity_n)
        self.relation_num = int(args.relation_num)
        self.latdim = int(args.latdim)
        
        self.uEmbeds = nn.Parameter(init((self.user_num, self.latdim)))
        self.eEmbeds = nn.Parameter(init((self.entity_num, self.latdim)))
        self.rEmbeds = nn.Parameter(init((self.relation_num, self.latdim)))

        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(int(args.gnn_layer))])
        self.rgat = GroupAwareRGAT(self.latdim, int(args.layer_num_kg), float(args.mess_dropout_rate))

        self.kg_dict = handler.kg_dict
        self.edge_index, self.edge_type = self.sampleEdgeFromDict(self.kg_dict, triplet_num=int(args.triplet_num))

        # 预计算物品到群体的语义化映射，注册为缓冲区自动同步设备
        item_to_cluster = self._precompute_item_to_cluster()
        self.register_buffer('item_to_cluster', item_to_cluster)

    def _precompute_item_to_cluster(self):
        """基于物品嵌入与群体中心的余弦相似度，计算每个物品所属的群体"""
        item_embeds = self.eEmbeds[:self.item_num].detach()
        # 确保所有张量在同一设备
        device = self.cluster_centers.device
        item_embeds = item_embeds.to(device)
        
        cluster_centers_norm = F.normalize(self.cluster_centers, dim=1)
        item_embeds_norm = F.normalize(item_embeds, dim=1)
        
        # 计算相似度矩阵
        sim_matrix = torch.mm(item_embeds_norm, cluster_centers_norm.t())
        # 每个物品分配到相似度最高的群体
        item_to_cluster = torch.argmax(sim_matrix, dim=1)
        return item_to_cluster

    # 动态更新物品-群体映射（由Coach控制更新间隔）
    def update_item_to_cluster(self):
        """动态更新物品-群体映射，让物品归属随群体权重学习自适应调整"""
        new_item_to_cluster = self._precompute_item_to_cluster()
        self.item_to_cluster.data.copy_(new_item_to_cluster)

    def getEntityEmbeds(self):
        return self.eEmbeds

    def getUserEmbeds(self):
        return self.uEmbeds

    def forward(self, adj, mess_dropout=True, kg=None, group_weights=None):
        """
        直接接收group_weights作为参数
        不保存为实例变量，确保计算图完整连续
        """
        if kg is None:
            kg = [self.edge_index, self.edge_type]

        # 直接传入group_weights和预计算的item_to_cluster
        hids_KG = self.rgat.forward(
            self.eEmbeds, self.rEmbeds, kg, mess_dropout,
            group_weights=group_weights,
            item_to_cluster=self.item_to_cluster
        )

        embeds = torch.concat([self.uEmbeds, hids_KG[:self.item_num, :]], axis=0)
        embedsLst = [embeds]
        for gcn in self.gcnLayers:
            embeds = gcn(adj, embedsLst[-1])
            embedsLst.append(embeds)
        embeds = sum(embedsLst)

        return embeds[:self.user_num], embeds[self.user_num:]

    def sampleEdgeFromDict(self, kg_dict, triplet_num=None):
        sampleEdges = []
        for h in kg_dict:
            t_list = kg_dict[h]
            for r, t in t_list:
                sampleEdges.append([h, t, r])
        return self.getEdges(sampleEdges)

    def getEdges(self, kg_edges):
        graph_tensor = torch.tensor(kg_edges)
        index = graph_tensor[:, :-1]
        type = graph_tensor[:, -1]
        return index.t().long().cuda(), type.long().cuda()