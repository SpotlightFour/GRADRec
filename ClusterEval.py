import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from scipy.sparse import coo_matrix
import umap
import matplotlib.pyplot as plt
from collections import defaultdict


class ClusterEvaluator:
    def __init__(self, user_embeds, trn_mat_coo):
        # L2归一化用户嵌入
        norms = np.linalg.norm(user_embeds, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        self.user_embeds = user_embeds / norms

        self.trn_mat = trn_mat_coo.tocsr()
        self.user_num = user_embeds.shape[0]

    def elbow_method(self, k_candidates=[8, 16, 32, 64, 128, 256]):
        """手肘法：计算不同K值的聚类惯性"""
        inertias = []
        for k in k_candidates:
            kmeans = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=42)
            kmeans.fit(self.user_embeds)
            inertias.append(kmeans.inertia_)
        return k_candidates, inertias

    def silhouette_score_eval(self, k_candidates=[8, 16, 32, 64, 128, 256]):
        """轮廓系数：评估聚类紧密度与分离度"""
        scores = []
        for k in k_candidates:
            kmeans = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=42)
            cluster_ids = kmeans.fit_predict(self.user_embeds)
            score = silhouette_score(self.user_embeds, cluster_ids, sample_size=10000)
            scores.append(score)
        return k_candidates, scores

    def cluster(self, k=64):
        """执行最终K-Means聚类"""
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        cluster_ids = kmeans.fit_predict(self.user_embeds)
        # 归一化聚类中心
        cluster_centers = kmeans.cluster_centers_
        center_norms = np.linalg.norm(cluster_centers, axis=1, keepdims=True)
        center_norms[center_norms == 0] = 1e-10
        cluster_centers = cluster_centers / center_norms
        return cluster_ids, cluster_centers

    def evaluate_intra_cluster(self, cluster_ids):
        """群体内兴趣一致性：嵌入余弦相似度 + 交互Jaccard重叠率"""
        intra_sim = []
        cluster_user_dict = defaultdict(list)
        for uid, cid in enumerate(cluster_ids):
            cluster_user_dict[cid].append(uid)

        # 嵌入余弦相似度
        for cid, uids in cluster_user_dict.items():
            if len(uids) < 2:
                continue
            sample_uids = uids[:min(100, len(uids))]
            embeds = self.user_embeds[sample_uids]
            sim_matrix = np.dot(embeds, embeds.T)
            mask = np.eye(len(sample_uids), dtype=bool)
            avg_sim = (sim_matrix[~mask].mean())
            intra_sim.append(avg_sim)

        # 交互Jaccard重叠率
        jaccard_scores = []
        for cid, uids in cluster_user_dict.items():
            if len(uids) < 2:
                continue
            sample_uids = uids[:min(50, len(uids))]
            inters = [set(self.trn_mat[uid].indices) for uid in sample_uids]
            pair_jaccard = []
            for i in range(len(inters)):
                for j in range(i + 1, len(inters)):
                    inter = len(inters[i] & inters[j])
                    union = len(inters[i] | inters[j])
                    if union > 0:
                        pair_jaccard.append(inter / union)
            if pair_jaccard:
                jaccard_scores.append(np.mean(pair_jaccard))

        return np.mean(intra_sim) if intra_sim else 0, np.mean(jaccard_scores) if jaccard_scores else 0

    def evaluate_inter_cluster(self, cluster_ids, cluster_centers):
        """群体间兴趣差异性：中心余弦相似度 + 组间方差占比"""
        # 群体中心余弦相似度
        center_sim_matrix = np.dot(cluster_centers, cluster_centers.T)
        mask = np.eye(len(cluster_centers), dtype=bool)
        avg_inter_sim = center_sim_matrix[~mask].mean()

        # 组间方差占比
        cluster_user_dict = defaultdict(list)
        for uid, cid in enumerate(cluster_ids):
            cluster_user_dict[cid].append(uid)

        total_var = np.var(self.user_embeds, axis=0).mean()
        within_var = 0
        valid_clusters = 0
        for cid, uids in cluster_user_dict.items():
            if len(uids) < 2:
                continue
            within_var += np.var(self.user_embeds[uids], axis=0).mean() * len(uids)
            valid_clusters += 1
        if valid_clusters > 0:
            within_var /= self.user_num
        between_var_ratio = (total_var - within_var) / total_var if total_var > 0 else 0

        return avg_inter_sim, between_var_ratio

    def visualize_umap(self, cluster_ids, save_path='umap_cluster_mind.png'):
        """UMAP聚类可视化"""
        print("Running UMAP visualization (this may take 1-2 minutes)...")
        # 采样2万用户加速
        sample_idx = np.random.choice(self.user_num, min(20000, self.user_num), replace=False)
        sample_embeds = self.user_embeds[sample_idx]
        sample_cluster_ids = cluster_ids[sample_idx]

        # UMAP降维
        reducer = umap.UMAP(n_neighbors=50, min_dist=0.3, random_state=42)
        embeds_2d = reducer.fit_transform(sample_embeds)

        # 绘制散点图
        plt.figure(figsize=(12, 10))
        scatter = plt.scatter(embeds_2d[:, 0], embeds_2d[:, 1], c=sample_cluster_ids, cmap='Spectral', s=1, alpha=0.7)
        plt.colorbar(scatter, label='Cluster ID')
        plt.title('User Clustering Visualization (UMAP)', fontsize=14)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"UMAP visualization saved to {save_path}")