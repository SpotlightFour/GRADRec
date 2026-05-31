import numpy as np
import pickle
from ClusterEval import ClusterEvaluator

if __name__ == '__main__':
    # 1. 加载之前保存的结果
    print("Loading saved data...")
    user_embeds = np.load('user_embeddings_lightgcn.npy')
    with open('trn_mat_coo.pkl', 'rb') as f:
        trn_mat_coo = pickle.load(f)
    print(f"Data loaded: {user_embeds.shape[0]} users.")

    # 2. 重新评估
    print("Re-evaluating with normalized embeddings...")
    evaluator = ClusterEvaluator(user_embeds, trn_mat_coo)

    # 执行最终聚类（K=64）
    best_k = 64
    print(f"Running final clustering with K={best_k}...")
    cluster_ids, cluster_centers = evaluator.cluster(k=best_k)

    # 多维度评估
    print("Evaluating clustering quality...")
    intra_sim, intra_jaccard = evaluator.evaluate_intra_cluster(cluster_ids)
    inter_sim, between_var_ratio = evaluator.evaluate_inter_cluster(cluster_ids, cluster_centers)

    print("\n" + "=" * 50)
    print("【修正后的最终评估结果】")
    print(f"[Intra-cluster] 群体内平均余弦相似度: {intra_sim:.4f}")
    print(f"[Intra-cluster] 群体内平均Jaccard重叠率: {intra_jaccard:.4f}")
    print(f"[Inter-cluster] 群体间平均余弦相似度: {inter_sim:.4f}")
    print(f"[Inter-cluster] 组间方差占比: {between_var_ratio:.4f}")
    print("=" * 50 + "\n")

    # 保存修正后的聚类结果
    np.save('user_cluster_ids_normalized.npy', cluster_ids)
    np.save('cluster_centers_normalized.npy', cluster_centers)
    print("Corrected clustering results saved.")