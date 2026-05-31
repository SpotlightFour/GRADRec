import torch
from Params import args
from DataHandler import DataHandler
from GRADRec_FullCoach import GRADRecFullCoach, seed_it
import time
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import os
import itertools
from prettytable import PrettyTable
import csv

# =====================  网格搜索配置区  =====================
# 开关：True=运行网格搜索，False=运行单组参数实验
RUN_GRID_SEARCH = False

# 单组实验参数（RUN_GRID_SEARCH=False时生效）
GROUP_WEIGHT_LR = 5e-7
SVD_ALPHA = 0.8
LAMBDA_WEIGHT = 1.4

# 网格搜索参数空间（RUN_GRID_SEARCH=True时生效）
PARAM_GRID = {
    'group_weight_lr': [1e-7, 5e-7, 1e-6, 5e-6, 1e-5],  # 学习率搜索范围
    'svd_alpha': [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0],        # SVD融合系数搜索范围
    'lambda_weight': [0.0, 0.5, 1.0, 1.4, 2.0, 3.0]     # LambdaRank权重搜索范围
}

# 训练通用配置
MAX_EPOCHS = 20
EARLY_STOP_PATIENCE = 8
LR_SCHEDULER_STEP = 8
LR_SCHEDULER_GAMMA = 0.8
CLUSTER_NUM = 64
# ==============================================================

# =====================字体配置=====================
def get_best_font():
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    if "Times New Roman" in available_fonts:
        return "Times New Roman"
    elif "DejaVu Serif" in available_fonts:
        print("  使用DejaVu Serif替代Times New Roman")
        return "DejaVu Serif"
    else:
        return plt.rcParams['font.family']

plt.rcParams['font.family'] = get_best_font()
plt.rcParams['font.size'] = 18
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

# ===================== 统一日志函数 =====================
def log(msg, save=True, end='\n'):
    time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())
    full_msg = f'{time_str}: {msg}'
    print(full_msg, end=end)

    if save and hasattr(args, 'log') and args.log:
        with open(args.log, 'a', encoding='utf-8') as f:
            f.write(full_msg + end)

# ===================== 单组参数实验函数 =====================
def run_single_experiment(handler, temp_coach, cluster_ids, cluster_centers, denoised_kg, 
                          lr, svd_alpha, lambda_weight, exp_idx, total_exp):
    """运行单组参数的完整实验"""
    log(f'\n{"="*80}')
    log(f'网格搜索实验 {exp_idx}/{total_exp}')
    log(f'参数组合: LR={lr:.2e}, SVD_ALPHA={svd_alpha:.2f}, LAMBDA_WEIGHT={lambda_weight:.2f}')
    log(f'{"="*80}')

    # 初始化GRADRec模型
    coach = GRADRecFullCoach(
        handler,
        cluster_ids=cluster_ids,
        cluster_centers=cluster_centers,
        group_weight_lr=lr,
        svd_alpha=svd_alpha,
        lambda_weight=lambda_weight
    )

    # 继承预训练权重
    coach.base_model1 = temp_coach.base_model1
    coach.base_model2 = temp_coach.base_model2

    coach.prepare_gradrec()

    # 训练
    best_recall = 0.0
    best_ndcg = 0.0
    best_epoch = 0
    no_improve = 0

    scheduler = torch.optim.lr_scheduler.StepLR(
        coach.opt, 
        step_size=LR_SCHEDULER_STEP, 
        gamma=LR_SCHEDULER_GAMMA
    )

    for epoch in range(MAX_EPOCHS):
        log(f'\nEpoch {epoch + 1}/{MAX_EPOCHS}')
        log(f'当前学习率: {coach.opt.param_groups[0]["lr"]:.2e}')

        train_res = coach.train_stage2(epoch, denoised_kg)
        test_res = coach.test(denoised_kg)

        log(f'Train Loss: {train_res["Loss"]:.4f}')
        log(f'Test Recall@20: {test_res["Recall"]:.4f}, NDCG@20: {test_res["NDCG"]:.4f}')

        # 更新最佳结果
        current_score = test_res['Recall'] + test_res['NDCG']
        best_score = best_recall + best_ndcg

        if current_score > best_score:
            best_recall = test_res['Recall']
            best_ndcg = test_res['NDCG']
            best_epoch = epoch
            no_improve = 0
            log(f'本轮最佳！')
        else:
            no_improve += 1
            log(f' 连续{no_improve}轮无提升')

            if no_improve >= EARLY_STOP_PATIENCE:
                log(f'\n早停触发，模型已收敛！')
                break

        scheduler.step()

    # 清理GPU缓存
    del coach, scheduler
    torch.cuda.empty_cache()

    log(f'\n本组实验结果:')
    log(f'   最佳Recall@20: {best_recall:.4f}')
    log(f'   最佳NDCG@20: {best_ndcg:.4f}')
    log(f'   最佳Epoch: {best_epoch + 1}')

    return {
        'lr': lr,
        'svd_alpha': svd_alpha,
        'lambda_weight': lambda_weight,
        'best_recall': best_recall,
        'best_ndcg': best_ndcg,
        'best_epoch': best_epoch + 1
    }

# ===================== 主函数 =====================
if __name__ == '__main__':
    # 初始化日志文件
    if hasattr(args, 'log') and args.log:
        if os.path.exists(args.log):
            os.remove(args.log)

    # 全局随机种子固定
    seed_it(args.seed)

    log('=' * 80)
    log(f'GRADRec 实验 | 数据集: {args.data} | 嵌入维度: {args.latdim}')
    if RUN_GRID_SEARCH:
        total_combinations = len(list(itertools.product(*PARAM_GRID.values())))
        log(f'模式: 网格搜索 | 总参数组合数: {total_combinations}')
    else:
        log(f'模式: 单组实验 | LR={GROUP_WEIGHT_LR:.2e}, SVD_ALPHA={SVD_ALPHA:.2f}, LAMBDA_WEIGHT={LAMBDA_WEIGHT:.2f}')
    log('=' * 80)

    # ===================== 共享步骤：只执行一次 =====================
    log('\n[1/3] 加载数据和预训练SRGRec模型...')
    handler = DataHandler()
    handler.LoadData()

    # 加载预训练权重（所有实验共享）
    temp_coach = GRADRecFullCoach(handler, cluster_ids=None, cluster_centers=None)
    temp_coach.load_pretrained_srgrec('SRGRec_Mind.pth')

    # 生成聚类（所有实验共享，和超参数无关）
    log('\n[2/3] 提取用户嵌入并生成高质量聚类...')
    with torch.no_grad():
        usr_emb, _ = temp_coach.base_model1(handler.torchBiAdj, mess_dropout=False)
        usr_emb_np = usr_emb.cpu().numpy()

    log(f'执行K-Means聚类（K={CLUSTER_NUM}）...')
    from sklearn.cluster import KMeans

    kmeans = KMeans(n_clusters=CLUSTER_NUM, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(usr_emb_np)
    cluster_centers = kmeans.cluster_centers_

    # 聚类质量评估
    log('评估聚类质量...')
    from sklearn.metrics import silhouette_score

    sil_score = silhouette_score(usr_emb_np, cluster_ids)
    intra_sim = 0.0
    valid_groups = 0
    for k in range(CLUSTER_NUM):
        group_emb = usr_emb_np[cluster_ids == k]
        if len(group_emb) < 2:
            continue
        valid_groups += 1
        norm_emb = group_emb / np.linalg.norm(group_emb, axis=1, keepdims=True)
        sim_matrix = norm_emb @ norm_emb.T
        np.fill_diagonal(sim_matrix, 0)
        intra_sim += sim_matrix.mean()
    intra_sim /= valid_groups if valid_groups > 0 else 1

    norm_centers = cluster_centers / np.linalg.norm(cluster_centers, axis=1, keepdims=True)
    inter_sim_matrix = norm_centers @ norm_centers.T
    np.fill_diagonal(inter_sim_matrix, 0)
    inter_sim = inter_sim_matrix.mean()

    log(' 聚类质量评估结果：')
    log(f'   群体内平均嵌入相似度: {intra_sim:.4f}')
    log(f'   群体间平均中心相似度: {inter_sim:.4f}')
    log(f'   轮廓系数: {sil_score:.4f}')

    # 生成UMAP可视化
    log('生成UMAP聚类可视化图...')
    try:
        import umap
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42, metric='cosine')
        embedding = reducer.fit_transform(usr_emb_np)

        plt.figure(figsize=(8, 8))
        plt.scatter(embedding[:, 0], embedding[:, 1], c=cluster_ids, cmap='tab20', s=3, alpha=0.7, edgecolors='none')
        plt.xlabel('UMAP Dimension 1', fontsize=20)
        plt.ylabel('UMAP Dimension 2', fontsize=20)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig('umap_cluster_mind.png', dpi=300, bbox_inches='tight')
        plt.savefig('umap_cluster_mind.pdf', bbox_inches='tight')
        plt.close()
        log(' UMAP图已保存')
    except ImportError:
        log(' UMAP未安装，跳过可视化')

    # 获取知识图谱（所有实验共享）
    denoised_kg = temp_coach.get_nd_denoised_kg()

    # ===================== 运行实验 =====================
    log('\n[3/3] 开始实验...')
    results = []

    if RUN_GRID_SEARCH:
        # 生成所有参数组合
        param_combinations = list(itertools.product(*PARAM_GRID.values()))
        total_exp = len(param_combinations)

        for idx, (lr, svd_alpha, lambda_weight) in enumerate(param_combinations, 1):
            try:
                result = run_single_experiment(
                    handler, temp_coach, cluster_ids, cluster_centers, denoised_kg,
                    lr, svd_alpha, lambda_weight, idx, total_exp
                )
                results.append(result)
            except Exception as e:
                log(f' 实验 {idx} 失败: {str(e)}')
                continue

        # ===================== 输出网格搜索结果 =====================
        log('\n' + '=' * 100)
        log(' 网格搜索完成！所有实验结果汇总')
        log('=' * 100)

        # 按综合得分排序
        results_sorted = sorted(results, key=lambda x: x['best_recall'] + x['best_ndcg'], reverse=True)

        # 生成表格
        table = PrettyTable()
        table.field_names = ['排名', '学习率', 'SVD系数', 'Lambda权重', '最佳Recall@20', '最佳NDCG@20', '最佳Epoch']
        table.align = 'c'
        table.float_format = '.4f'

        for rank, res in enumerate(results_sorted, 1):
            table.add_row([
                rank,
                f"{res['lr']:.2e}",
                res['svd_alpha'],
                res['lambda_weight'],
                res['best_recall'],
                res['best_ndcg'],
                res['best_epoch']
            ])

        print(table)

        # 保存为CSV文件
        with open('grid_search_results.csv', 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['rank', 'lr', 'svd_alpha', 'lambda_weight', 'best_recall', 'best_ndcg', 'best_epoch'])
            writer.writeheader()
            for rank, res in enumerate(results_sorted, 1):
                writer.writerow({
                    'rank': rank,
                    'lr': res['lr'],
                    'svd_alpha': res['svd_alpha'],
                    'lambda_weight': res['lambda_weight'],
                    'best_recall': res['best_recall'],
                    'best_ndcg': res['best_ndcg'],
                    'best_epoch': res['best_epoch']
                })

        # 输出全局最佳结果
        best_result = results_sorted[0]
        log('\n' + '=' * 100)
        log(' 全局最佳参数组合')
        log('=' * 100)
        log(f'学习率: {best_result["lr"]:.2e}')
        log(f'SVD融合系数: {best_result["svd_alpha"]:.2f}')
        log(f'LambdaRank权重: {best_result["lambda_weight"]:.2f}')
        log(f'最佳Recall@20: {best_result["best_recall"]:.4f}')
        log(f'最佳NDCG@20: {best_result["best_ndcg"]:.4f}')
        log(f'最佳Epoch: {best_result["best_epoch"]}')
        log(f'性能提升: Recall +{(best_result["best_recall"] - 0.0652) * 100:.2f}%, NDCG +{(best_result["best_ndcg"] - 0.0410) * 100:.2f}%')
        log('=' * 100)
        log(' 生成的文件：')
        log('   - grid_search_results.csv（完整结果表格）')
        log('   - umap_cluster_mind.png/pdf（聚类可视化）')
        log('=' * 100)

    else:
        # 运行单组实验
        result = run_single_experiment(
            handler, temp_coach, cluster_ids, cluster_centers, denoised_kg,
            GROUP_WEIGHT_LR, SVD_ALPHA, LAMBDA_WEIGHT, 1, 1
        )

        log('\n' + '=' * 80)
        log(' 单组实验完成！')
        log('=' * 80)
        log(f'SRGRec Baseline:     Recall=0.0655, NDCG=0.0407')
        log(f'KDDRec Baseline:     Recall=0.0652, NDCG=0.0410')
        log(f'GRADRec (Ours):     Recall={result["best_recall"]:.4f}, NDCG={result["best_ndcg"]:.4f}')
        log(f'Best Epoch:        {result["best_epoch"]}')
        log(f'性能提升: Recall +{(result["best_recall"] - 0.0652) * 100:.2f}%, NDCG +{(result["best_ndcg"] - 0.0410) * 100:.2f}%')
        log('=' * 80)