import torch
import Utils.TimeLogger as logger
from Utils.TimeLogger import log
from Params import args
from Denoise import Denoise
from DualviewDiff import DualviewDiffusion
from DataHandler import DataHandler
import numpy as np
from torch import nn
import torch.nn.functional as F
from Utils.Utils import *
import os
import random
# 多尺度SVD依赖
from sklearn.utils.extmath import randomized_svd
from GRADRec_Model import GroupWeightMLP, GRADRecModel, Model


def seed_it(seed):
    random.seed(seed)
    os.environ["PYTHONSEED"] = str(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)


# ===================== GRADRec完整训练器【终极修复：直接传递group_weights】=====================
class GRADRecFullCoach:
    def __init__(self, handler, cluster_ids=None, cluster_centers=None, 
                 group_weight_lr=None, svd_alpha=None, lambda_weight=None):
        self.handler = handler
        self.cluster_ids = cluster_ids
        self.cluster_centers = cluster_centers
        self.use_clustering = (cluster_ids is not None) and (cluster_centers is not None)

        # 数据集自适应超参数配置
        dataset_name = args.data.lower()
        if dataset_name == 'mind':
            self.group_weight_lr = group_weight_lr if group_weight_lr is not None else 5e-7
            self.svd_alpha = svd_alpha if svd_alpha is not None else 0.5
            self.lambda_weight = lambda_weight if lambda_weight is not None else 1.4
            self.update_mapping_interval = 2  # 每2轮更新一次映射
            self.enable_group_weights = True
            self.enable_svd_fusion = True
            self.finetune_rgat = True  # MIND需要微调RGAT注意力
        elif dataset_name == 'lastfm':
            self.group_weight_lr = group_weight_lr if group_weight_lr is not None else 1e-6  # 梯度正常流动后使用稍高学习率
            self.svd_alpha = svd_alpha if svd_alpha is not None else 0.0  # LastFM关闭SVD效果更好
            self.lambda_weight = lambda_weight if lambda_weight is not None else 0.05  # 极少量LambdaRank
            self.update_mapping_interval = 10  # 每10轮更新一次映射
            self.enable_group_weights = True
            self.enable_svd_fusion = False
            self.finetune_rgat = False  # LastFM不需要微调RGAT
        elif dataset_name == 'alibaba':
            self.group_weight_lr = group_weight_lr if group_weight_lr is not None else 1e-6  # 梯度正常流动后使用稍高学习率
            self.svd_alpha = svd_alpha if svd_alpha is not None else 0.0  # 先关闭SVD验证核心效果
            self.lambda_weight = lambda_weight if lambda_weight is not None else 0.05  # 极少量LambdaRank
            self.update_mapping_interval = 5  # 每5轮更新一次映射
            self.enable_group_weights = True
            self.enable_svd_fusion = False
            self.finetune_rgat = False  # Alibaba禁用RGAT微调，避免破坏预训练权重

        print('='*50)
        print(f'数据集: {dataset_name.upper()}')
        print(f'USER: {int(args.user)}, ITEM: {int(args.item)}')
        if self.use_clustering:
            print(f'GROUPS: {cluster_centers.shape[0]}')
        else:
            print('GROUPS: 1 (临时模式，仅用于加载预训练权重)')
        print(f'超参数: lr={self.group_weight_lr:.1e}, svd_alpha={self.svd_alpha:.2f}, lambda={self.lambda_weight:.2f}')
        print('='*50)
        
        self.metrics = {'Recall': [], 'NDCG': []}
        self.svd_emb = None

    def load_pretrained_srgrec(self, model_path='SRGRec_Mind.pth'):
        """加载预训练SRGRec基线（完全保留原始逻辑）"""
        log('Loading pretrained SRGRec baseline...')

        # 初始化核心模型
        self.base_model1 = Model(self.handler).cuda()
        self.base_model2 = Model(self.handler).cuda()

        # 初始化扩散模块（占位，不参与训练）
        out_dims = eval(args.dims) + [int(args.entity_n)]
        in_dims = out_dims[::-1]
        self.noisy_denoise_model = Denoise(in_dims, out_dims, int(args.d_emb_size), norm=args.norm).cuda()
        self.sound_denoise_model = Denoise(in_dims, out_dims, int(args.d_emb_size), norm=args.norm).cuda()
        self.noisy_diffusion_model = DualviewDiffusion(float(args.noise_scale), float(args.noise_min),
                                                       float(args.noise_max), int(args.steps)).cuda()
        self.sound_diffusion_model = DualviewDiffusion(float(args.noise_scale), float(args.noise_min),
                                                       float(args.noise_max), int(args.steps)).cuda()

        # 加载预训练权重
        if os.path.exists(model_path):
            ckpt = torch.load(model_path, map_location='cuda', weights_only=False)
            self.base_model1.load_state_dict(ckpt['model1'])
            self.base_model2.load_state_dict(ckpt['model2'])

            log(f'SRGRec预训练权重加载成功！')
            if 'recall' in ckpt and 'ndcg' in ckpt:
                log(f'  SRGRec基线性能：Recall={ckpt["recall"]:.4f}, NDCG={ckpt["ndcg"]:.4f}')
        else:
            log(f'权重文件 {model_path} 不存在！')
            exit(-1)

        # 冻结所有基线模块
        for param in self.base_model1.parameters():
            param.requires_grad = False
        for param in self.base_model2.parameters():
            param.requires_grad = False

        # 将base_model1设置为eval模式，测试时不会有Dropout
        self.base_model1.eval()
        self.base_model2.eval()

        log('SRGRec基线加载完成，已全部冻结并设置为eval模式')

    def prepare_gradrec(self):
        """初始化GRADRec并继承基线权重【修复：轻量级微调RGAT注意力】"""
        log('Initializing GRADRec model...')
        num_groups = self.cluster_centers.shape[0]
        self.gradrec_model = GRADRecModel(self.handler, self.cluster_ids, self.cluster_centers).cuda()
        
        # 初始化群体权重MLP
        self.group_weight_mlp = GroupWeightMLP(int(args.entity_n), num_groups, int(args.relation_num)).cuda()

        # 100%继承基线权重
        self.gradrec_model.uEmbeds.data.copy_(self.base_model1.uEmbeds.data)
        self.gradrec_model.eEmbeds.data.copy_(self.base_model1.eEmbeds.data)
        self.gradrec_model.rEmbeds.data.copy_(self.base_model1.rEmbeds.data)
        self.gradrec_model.rgat.load_state_dict(self.base_model1.rgat.state_dict())
        self.gradrec_model.gcnLayers.load_state_dict(self.base_model1.gcnLayers.state_dict())

        # 只冻结嵌入层和GCN层，允许微调RGAT的注意力权重W（仅1个参数）
        self.gradrec_model.uEmbeds.requires_grad = False
        self.gradrec_model.eEmbeds.requires_grad = False
        self.gradrec_model.rEmbeds.requires_grad = False
        for param in self.gradrec_model.gcnLayers.parameters():
            param.requires_grad = False
        
        # 根据数据集决定是否微调RGAT注意力
        if self.finetune_rgat:
            self.gradrec_model.rgat.W.requires_grad = True
            log('启用RGAT注意力权重微调')
        else:
            self.gradrec_model.rgat.W.requires_grad = False
            log('禁用RGAT注意力权重微调')

        # 预计算多尺度SVD协同特征
        if self.enable_svd_fusion:
            log('Precomputing multi-scale SVD collaborative features...')
            adj_np = self.handler.torchBiAdj.cpu().to_dense().numpy()
            scales = [2, 5, 8]
            svd_embeddings = []

            for q in scales:
                U, S, VT = randomized_svd(adj_np, n_components=q, random_state=42)
                emb = U @ np.diag(S)
                proj = nn.Linear(q, int(args.latdim), bias=False).cuda()
                svd_emb = proj(torch.tensor(emb, dtype=torch.float32).cuda())
                svd_embeddings.append(F.normalize(svd_emb))

            self.svd_emb = 0.4 * svd_embeddings[0] + 0.3 * svd_embeddings[1] + 0.3 * svd_embeddings[2]
            log('Multi-scale SVD features computed!')

        # 优化器：同时训练群体权重MLP和RGAT注意力权重W（如果启用）
        params_to_train = list(self.group_weight_mlp.parameters())
        if self.finetune_rgat:
            params_to_train.append(self.gradrec_model.rgat.W)
        
        self.opt = torch.optim.Adam(
            params_to_train,
            lr=self.group_weight_lr,
            weight_decay=1e-5
        )

        log('GRADRec ready (only training group weights and optional RGAT attention)')

    def get_nd_denoised_kg(self):
        """从handler中获取知识图谱边信息（完全保留原始逻辑）"""
        graph_tensor = torch.tensor(self.handler.kg_edges)
        index = graph_tensor[:, :-1]
        type = graph_tensor[:, -1]
        return (index.t().long().cuda(), type.long().cuda())

    def train_stage2(self, ep, denoised_kg):
        """轻量训练：仅优化群体权重MLP和可选RGAT注意力【终极修复：直接传递group_weights】"""
        # 训练时切换到train模式
        self.gradrec_model.train()
        
        trn_loader = self.handler.trnLoader
        trn_loader.dataset.negSampling()
        ep_loss, ep_bpr, ep_lambda = 0, 0, 0
        steps = len(trn_loader)

        for i, (ancs, poss, negs) in enumerate(trn_loader):
            ancs, poss, negs = ancs.long().cuda(), poss.long().cuda(), negs.long().cuda()

            self.opt.zero_grad()

            # 直接计算group_weights并传入forward
            # 不保存为实例变量，确保计算图完整连续
            group_weights = self.group_weight_mlp()

            # 前向传播
            usr_emb, itm_emb = self.gradrec_model(
                self.handler.torchBiAdj, 
                kg=denoised_kg,
                group_weights=group_weights  # 直接传入，梯度正常流动
            )
            anc_emb, pos_emb, neg_emb = usr_emb[ancs], itm_emb[poss], itm_emb[negs]

            # BPR损失（完全保留）
            score_diff = pairPredict(anc_emb, pos_emb, neg_emb)
            bpr_loss = - (score_diff).sigmoid().log().sum() / int(args.batch)

            # 标准LambdaRank损失（完全保留）
            pos_scores = torch.sum(anc_emb * pos_emb, dim=1)
            neg_scores = torch.sum(anc_emb * neg_emb, dim=1)

            # 计算NDCG位置权重
            batch_size = len(pos_scores)
            ranks = torch.arange(1, batch_size + 1, device='cuda')
            delta_ndcg = 1.0 / torch.log2(ranks + 1)

            # LambdaRank核心
            lambda_loss = - (delta_ndcg * (pos_scores - neg_scores).sigmoid().log()).sum() / int(args.batch)

            # 总损失
            loss = bpr_loss + self.lambda_weight * lambda_loss

            ep_loss += loss.item()
            ep_bpr += bpr_loss.item()
            ep_lambda += lambda_loss.item()

            loss.backward()
            self.opt.step()

            if i % 100 == 0:
                log(f'E{ep}, Step{i}: loss={loss:.4f}, bpr={bpr_loss:.4f}, lambda={lambda_loss:.4f}', False, True)

        # 自适应物品-群体映射更新间隔
        if (ep + 1) % self.update_mapping_interval == 0:
            self.gradrec_model.update_item_to_cluster()
            log(f'Item-to-cluster mapping updated (interval={self.update_mapping_interval})!')

        return {'Loss': ep_loss / steps, 'BPR': ep_bpr / steps, 'Lambda': ep_lambda / steps}

    def test(self, denoised_kg):
        """测试模型性能【修复：测试时切换到eval模式，关闭所有Dropout】"""
        # 测试时切换到eval模式
        self.gradrec_model.eval()
        
        tst_loader = self.handler.tstLoader
        ep_recall, ep_ndcg = 0, 0
        num = len(tst_loader.dataset)

        with torch.no_grad():
            group_weights = self.group_weight_mlp()
            usr_emb_gradrec, itm_emb_gradrec = self.gradrec_model(
                self.handler.torchBiAdj, 
                mess_dropout=False, 
                kg=denoised_kg,
                group_weights=group_weights  # 直接传入
            )

            # 自适应SVD融合
            if self.enable_svd_fusion:
                usr_emb = usr_emb_gradrec + self.svd_alpha * self.svd_emb[:int(args.user)]
                itm_emb = itm_emb_gradrec + self.svd_alpha * self.svd_emb[int(args.user):]
            else:
                usr_emb = usr_emb_gradrec
                itm_emb = itm_emb_gradrec

        for usr, trn_mask in tst_loader:
            usr = usr.long().cuda()
            trn_mask = trn_mask.cuda()

            all_preds = torch.mm(usr_emb[usr], itm_emb.t())
            all_preds = all_preds * (1 - trn_mask) - trn_mask * 1e8
            _, top_locs = torch.topk(all_preds, int(args.topk))
            recall, ndcg = self.calc_res(top_locs.cpu().numpy(), tst_loader.dataset.tstLocs, usr)
            ep_recall += recall
            ep_ndcg += ndcg

        # 测试完成后切换回train模式
        self.gradrec_model.train()

        return {'Recall': ep_recall / num, 'NDCG': ep_ndcg / num}

    def calc_res(self, top_locs, tst_locs, bat_ids):
        """计算Recall和NDCG指标（完全保留原始逻辑）"""
        assert top_locs.shape[0] == len(bat_ids)
        all_recall = all_ndcg = 0
        for i in range(len(bat_ids)):
            tem_top_locs = list(top_locs[i])
            tem_tst_locs = tst_locs[bat_ids[i]]
            if tem_tst_locs is None: continue
            tst_num = len(tem_tst_locs)
            if tst_num == 0: continue
            max_dcg = np.sum([np.reciprocal(np.log2(loc + 2)) for loc in range(min(tst_num, int(args.topk)))])
            recall = dcg = 0
            for val in tem_tst_locs:
                if val in tem_top_locs:
                    recall += 1
                    dcg += np.reciprocal(np.log2(tem_top_locs.index(val) + 2))
            all_recall += recall / tst_num
            all_ndcg += dcg / max_dcg if max_dcg > 0 else 0
        return all_recall, all_ndcg