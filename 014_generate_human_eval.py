import pandas as pd
import random
import json
import os

# ==========================================
# 1. 配置文件路径 (读取你跑成功的 v2 数据)
# ==========================================
EXPERIMENT_FILES = [
    {"id": "Direct LLM", "path": "idoms_1000/exp_1_direct_llm_v2.csv"},
    {"id": "Vector Search", "path": "idoms_1000/exp_2_vector_search_v2.csv"},
    {"id": "Static GNN", "path": "idoms_1000/exp_3_static_gnn_v2.csv"},
    {"id": "Ours",   "path": "idoms_1000/exp_4_ours_dynamic_gnn_v2.csv"}
]

OUTPUT_EXCEL = "idoms_1000/Human_Evaluation_Blind_Test.xlsx"
MAPPING_JSON = "idoms_1000/blind_test_mapping.json"

def main():
    print("🚀 正在整合四组实验数据...")
    
    data_dict = {}
    for exp in EXPERIMENT_FILES:
        if not os.path.exists(exp['path']):
            print(f"❌ 找不到文件: {exp['path']}，请确保前面的步骤已经跑完。")
            return
        df = pd.read_csv(exp['path'])
        for _, row in df.iterrows():
            zh_sent = row['Chinese_Sentence']
            if zh_sent not in data_dict:
                data_dict[zh_sent] = {}
            data_dict[zh_sent][exp['id']] = row['Final_English_Translation']

    blind_test_rows = []
    answer_key = {} 
    
    for idx, (zh_sent, translations) in enumerate(data_dict.items()):
        models = list(translations.keys())
        trans_texts = list(translations.values())
        
        # 🎲 核心机制：随机打乱顺序！这样你在打分时绝对不知道哪个翻译是哪个模型生成的。
        combined = list(zip(models, trans_texts))
        random.shuffle(combined)
        shuffled_models, shuffled_texts = zip(*combined)
        
        # 记录真实身份 (加密密钥)
        answer_key[f"Sentence_{idx+1}"] = {
            "Chinese": zh_sent,
            "A_is": shuffled_models[0],
            "B_is": shuffled_models[1],
            "C_is": shuffled_models[2],
            "D_is": shuffled_models[3]
        }
        
        # 生成问卷行
        blind_test_rows.append({
            "ID": f"Sentence_{idx+1}",
            "中文原句": zh_sent,
            "Translation_A": shuffled_texts[0],
            "Score_A (1-5)": "", 
            "Translation_B": shuffled_texts[1],
            "Score_B (1-5)": "",
            "Translation_C": shuffled_texts[2],
            "Score_C (1-5)": "",
            "Translation_D": shuffled_texts[3],
            "Score_D (1-5)": ""
        })

    out_df = pd.DataFrame(blind_test_rows)
    try:
        # 尝试生成漂亮的 Excel
        with pd.ExcelWriter(OUTPUT_EXCEL, engine='openpyxl') as writer:
            out_df.to_excel(writer, index=False, sheet_name='Blind_Test')
            worksheet = writer.sheets['Blind_Test']
            worksheet.column_dimensions['B'].width = 50
            for col in ['C', 'E', 'G', 'I']: worksheet.column_dimensions[col].width = 40
        print(f"✅ 盲测问卷已生成: {OUTPUT_EXCEL}")
    except ImportError:
        # 如果没装 openpyxl，就退化成 CSV
        out_df.to_csv(OUTPUT_EXCEL.replace('.xlsx', '.csv'), index=False, encoding='utf-8-sig')
        print(f"✅ 盲测问卷已生成 (CSV格式): {OUTPUT_EXCEL.replace('.xlsx', '.csv')}")

    # 保存对照答案
    with open(MAPPING_JSON, "w", encoding="utf-8") as f:
        json.dump(answer_key, f, ensure_ascii=False, indent=4)
    print(f"🔒 盲测答案密钥已加密保存: {MAPPING_JSON} (在打完所有分数前，绝对不要偷看这个文件！)")

if __name__ == "__main__":
    main()