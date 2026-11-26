import pandas as pd
import numpy as np
import os

# 1. 配置文件路径 (请确保这3个文件都在 idoms_1000 文件夹下，并且名字对应)
files = [
    "idoms_1000/human_evaluation_blind_set_scored_.本1xlsx.xlsx", # 本科生1
    "idoms_1000/human_evaluation_blind_set本2.xlsx", # 本科生2
    "idoms_1000/成语评分表研1.xlsx",                  # 研究生1
    "idoms_1000/成语评分表研2.xlsx"                   # 研究生2
]

# 注意：如果你的 answer_key 也是 xlsx，请把下面这行也改成 .xlsx 和 pd.read_excel
key_file = "idoms_1000/human_evaluation_answer_key.csv" 

# 检查文件是否存在
for f in files + [key_file]:
    if not os.path.exists(f):
        print(f"❌ 找不到文件: {f}，请检查文件名和后缀！")
        exit()

print("📦 正在读取 Excel 文件，请稍候...")

# 2. 读取数据 (使用 read_excel 读取评分表)
dfs = [pd.read_excel(f) for f in files]

# 读取密钥文件 (如果你当时保存的是 csv 就用 read_csv，如果是 xlsx 就改成 read_excel)
if key_file.endswith('.csv'):
    df_key = pd.read_csv(key_file)
else:
    df_key = pd.read_excel(key_file)

models = ["Direct_LLM", "Vector_Search", "Static_GNN", "Causal_GNN"]
metrics = ["Adequacy", "Fluency", "Idiomaticity"]

results = {model: {m: [] for m in metrics} for model in models}

# 3. 逐行还原并计算 3 人的平均分
for idx, row in df_key.iterrows():
    model_mapping = {
        "A": row["Translation_A_Model"],
        "B": row["Translation_B_Model"],
        "C": row["Translation_C_Model"],
        "D": row["Translation_D_Model"]
    }
    
    for letter, model in model_mapping.items():
        for m in metrics:
            col_name = f"{m}_{letter}"
            
            scores = []
            for df in dfs:
                try:
                    # 确保提取出来的是数字
                    val = float(df.loc[idx, col_name])
                    if not pd.isna(val):
                        scores.append(val)
                except Exception:
                    continue
                    
            if scores:
                results[model][m].append(np.mean(scores))

# 4. 打印最终用于论文 Table 3 的数据
print("\n" + "=" * 60)
print("| Model / Setup | Adequacy (Human) | Fluency (Human) | Idiomaticity (Human) |")
print("| :--- | :--- | :--- | :--- |")
for model in models:
    adq = np.mean(results[model]["Adequacy"])
    flu = np.mean(results[model]["Fluency"])
    idi = np.mean(results[model]["Idiomaticity"])
    print(f"| {model} | {adq:.2f} | {flu:.2f} | {idi:.2f} |")
print("=" * 60 + "\n")