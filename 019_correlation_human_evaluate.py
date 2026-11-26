import pandas as pd
import numpy as np
import os
import warnings
import pingouin as pg
from statsmodels.stats.inter_rater import fleiss_kappa

warnings.filterwarnings("ignore")

# 1. 配置文件路径
files = [
    "idoms_1000/human_evaluation_blind_set_scored_.本1xlsx.xlsx", # 本科生1 (离群点)
    "idoms_1000/human_evaluation_blind_set本2.xlsx",              # 本科生2
    "idoms_1000/成语评分表研1.xlsx",                                # 研究生1 (表头已手动修复)
    "idoms_1000/成语评分表研2.xlsx"                                 # 研究生2
]

def extract_flat_scores(df, dimension):
    cols = [f'{dimension}_A', f'{dimension}_B', f'{dimension}_C', f'{dimension}_D']
    scores = []
    for row_idx in range(len(df)):
        for col in cols:
            try:
                val = float(df.loc[row_idx, col])
                if np.isnan(val):
                    val = 3.0
            except Exception:
                val = 3.0
            val = max(1, min(5, int(val)))
            scores.append(val)
    return scores

def calculate_icc(mat):
    n_raters, n_items = mat.shape
    targets = np.repeat(np.arange(n_items), n_raters)
    raters = np.tile(np.arange(n_raters), n_items)
    scores = mat.T.flatten()
    df_icc = pd.DataFrame({'targets': targets, 'raters': raters, 'scores': scores})
    try:
        icc_results = pg.intraclass_corr(data=df_icc, targets='targets', raters='raters', ratings='scores')
        return icc_results.loc[icc_results['Type'] == 'ICC3']['ICC'].values[0]
    except Exception as e:
        return np.nan

def calculate_fleiss(mat):
    n_raters, n_items = mat.shape
    table = np.zeros((n_items, 5))
    for i in range(n_items):
        for j in range(n_raters):
            table[i, int(mat[j, i]) - 1] += 1
    return fleiss_kappa(table)

def calculate_avg_pearson(mat):
    """计算平均皮尔逊相关系数 (Average Pearson Correlation)"""
    corr_matrix = pd.DataFrame(mat.T).corr()
    # 提取相关性矩阵的上三角部分（排除对角线的1）并求平均
    avg_pearson = corr_matrix.values[np.triu_indices_from(corr_matrix, k=1)].mean()
    return avg_pearson

def main():
    print("📦 正在读取清洗后的 Excel 评分文件...")
    dfs = []
    for f in files:
        if not os.path.exists(f):
             print(f"❌ 找不到文件: {f}")
             return
        # 统一使用第一行作为表头
        df = pd.read_excel(f, header=0)
        dfs.append(df)

    dims = ['Adequacy', 'Fluency', 'Idiomaticity']

    for dim in dims:
        print(f"\n" + "="*20 + f" {dim} " + "="*20)
        
        s0 = extract_flat_scores(dfs[0], dim)
        s1 = extract_flat_scores(dfs[1], dim)
        s2 = extract_flat_scores(dfs[2], dim)
        s3 = extract_flat_scores(dfs[3], dim)
        
        # --- 组1: 全部 4 名打分者 ---
        mat_4 = np.array([s0, s1, s2, s3])
        print(f"📊 【全部 4 人】:")
        print(f"  - Fleiss' Kappa  : {calculate_fleiss(mat_4):.4f}")
        print(f"  - Avg Pearson    : {calculate_avg_pearson(mat_4):.4f}")
        print(f"  - ICC (3,1)      : {calculate_icc(mat_4):.4f}")
        
        print("-" * 50)
        
        # --- 组2: 剔除本科生1后的 3 名靠谱打分者 ---
        mat_3 = np.array([s1, s2, s3])
        print(f"🎯 【剔除异常数据后 3 人 (论文使用)】:")
        print(f"  - Fleiss' Kappa  : {calculate_fleiss(mat_3):.4f}")
        print(f"  - Avg Pearson    : {calculate_avg_pearson(mat_3):.4f}  <-- 共识度指标")
        print(f"  - ICC (3,1)      : {calculate_icc(mat_3):.4f}  <-- 论文核心支撑")

    print("\n✅ 运行完毕！你可以直接将剔除异常后的 ICC 和 Pearson 数据写入论文了。")

if __name__ == "__main__":
    main()