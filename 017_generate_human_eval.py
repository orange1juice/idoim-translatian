import pandas as pd
import random
import os

# ==========================================
# 1. 配置文件路径
# ==========================================
FILES = {
    "Direct_LLM": "idoms_1000/exp_1_direct_llm_causal_500.csv",
    "Vector_Search": "idoms_1000/exp_2_vector_search_causal_500.csv",
    "Static_GNN": "idoms_1000/exp_3_static_gnn_causal_500.csv",
    "Causal_GNN": "idoms_1000/exp_4_ours_causal_gnn_500.csv"
}

OUT_EVAL_FILE = "idoms_1000/human_evaluation_blind_set.csv"
OUT_KEY_FILE = "idoms_1000/human_evaluation_answer_key.csv"

def main():
    print("📦 正在加载 4 个模型的最终翻译结果...")
    dfs = {}
    for name, path in FILES.items():
        if not os.path.exists(path):
            print(f"❌ 找不到文件: {path}")
            return
        dfs[name] = pd.read_csv(path)[['Idiom', 'Chinese_Sentence', 'Final_English_Translation']]
        dfs[name] = dfs[name].rename(columns={'Final_English_Translation': name})

    # 以 Direct_LLM 为基准进行合并
    merged_df = dfs["Direct_LLM"]
    for name in ["Vector_Search", "Static_GNN", "Causal_GNN"]:
        merged_df = pd.merge(merged_df, dfs[name], on=['Idiom', 'Chinese_Sentence'], how='inner')

    # 剔除包含 API FAILED 的废数据
    for name in FILES.keys():
        merged_df = merged_df[~merged_df[name].astype(str).str.contains(r"\[API FAILED\]|error", case=False, na=False)]

    print(f"✅ 成功合并有效数据：{len(merged_df)} 条")

    # 随机抽取 100 条 (固定 random_state 保证可复现)
    sample_size = min(100, len(merged_df))
    sampled_df = merged_df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    blind_eval_data = []
    answer_keys = []

    print(f"🔀 正在随机打乱模型顺序，生成盲评数据 ({sample_size} 条)...")
    for idx, row in sampled_df.iterrows():
        idiom = row['Idiom']
        sentence = row['Chinese_Sentence']
        
        # 提取 4 个模型的翻译并打乱顺序
        translations = [
            ("Direct_LLM", row["Direct_LLM"]),
            ("Vector_Search", row["Vector_Search"]),
            ("Static_GNN", row["Static_GNN"]),
            ("Causal_GNN", row["Causal_GNN"])
        ]
        random.shuffle(translations) # 核心：随机打乱！
        
        # 记录给专家的盲评表
        blind_eval_data.append({
            "ID": idx + 1,
            "Chinese_Idiom": idiom,
            "Chinese_Context": sentence,
            "Translation_A": translations[0][1],
            "Translation_B": translations[1][1],
            "Translation_C": translations[2][1],
            "Translation_D": translations[3][1],
            "Adequacy_A": "", "Fluency_A": "", "Idiomaticity_A": "",
            "Adequacy_B": "", "Fluency_B": "", "Idiomaticity_B": "",
            "Adequacy_C": "", "Fluency_C": "", "Idiomaticity_C": "",
            "Adequacy_D": "", "Fluency_D": "", "Idiomaticity_D": ""
        })
        
        # 记录你自己掌握的真实模型对应关系（答案密钥）
        answer_keys.append({
            "ID": idx + 1,
            "Translation_A_Model": translations[0][0],
            "Translation_B_Model": translations[1][0],
            "Translation_C_Model": translations[2][0],
            "Translation_D_Model": translations[3][0]
        })

    pd.DataFrame(blind_eval_data).to_csv(OUT_EVAL_FILE, index=False, encoding='utf-8-sig')
    pd.DataFrame(answer_keys).to_csv(OUT_KEY_FILE, index=False, encoding='utf-8-sig')

    print("\n🎉 生成完毕！")
    print(f"👉 请将【{OUT_EVAL_FILE}】发给评估专家（千万别发另一个文件！）。")
    print(f"👉 自己保留【{OUT_KEY_FILE}】用于后续的分数还原。")

if __name__ == "__main__":
    main()