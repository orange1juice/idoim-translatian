import os
import pandas as pd
import torch
import glob
from comet import load_from_checkpoint

# ==========================================
# 1. 核心配置参数
# ==========================================
# 模型现在在本地，我们不需要名字，只需要路径
LOCAL_MODEL_DIR = "comet_kiwi_model"

EXPERIMENT_FILES = [
    {"name": "Direct LLM", "input": "idoms_1000/exp_1_direct_llm_v2.csv", "output": "idoms_1000/comet_exp_1_v2.csv"},
    {"name": "Pure Vector Search", "input": "idoms_1000/exp_2_vector_search_v2.csv", "output": "idoms_1000/comet_exp_2_v2.csv"},
    {"name": "Static GNN", "input": "idoms_1000/exp_3_static_gnn_v2.csv", "output": "idoms_1000/comet_exp_3_v2.csv"},
    {"name": "Ours (Dynamic RAG-GNN)", "input": "idoms_1000/exp_4_ours_dynamic_gnn_v2.csv", "output": "idoms_1000/comet_exp_4_v2.csv"}
]

def main():
    print("🔍 正在扫描本地 COMET 模型文件...")
    
    # 自动去我们刚刚下载的文件夹里挖出 .ckpt 权重文件
    ckpt_files = glob.glob(os.path.join(LOCAL_MODEL_DIR, "**", "*.ckpt"), recursive=True)
    if not ckpt_files:
        print(f"❌ 致命错误：在 {LOCAL_MODEL_DIR} 文件夹中找不到模型权重！")
        print("请确保你已经在终端里成功运行了 huggingface-cli 下载命令。")
        return
        
    model_path = ckpt_files[0]
    print(f"✅ 找到本地模型: {model_path}")
    print("🧠 正在将 2GB 模型加载至内存/显存 (无需网络)...")
    
    # 直接加载，瞬间完成！
    model = load_from_checkpoint(model_path)
    model.eval()

    print("\n" + "="*60)
    print("🏆 开始批量计算 SOTA 语义评估指标: COMET-QE 🏆")
    print("="*60)

    final_summary = []

    for task in EXPERIMENT_FILES:
        print(f"\n📁 正在评估: {task['name']}")
        if not os.path.exists(task['input']):
            print(f"  [❌] 找不到文件，跳过: {task['input']}")
            continue
            
        df = pd.read_csv(task['input'])
        valid_df = df[~df['Final_English_Translation'].astype(str).str.contains(r"\[API FAILED\]", na=False)].copy()
        
        if valid_df.empty:
            print("  [❌] 没有有效数据可以评估。")
            continue

        data = []
        for _, row in valid_df.iterrows():
            data.append({
                "src": str(row['Chinese_Sentence']),
                "mt": str(row['Final_English_Translation'])
            })

        print(f"  📊 正在用深度学习模型逐句打分 (共 {len(data)} 句)...")
        # 充分利用你的显卡加速
        model_output = model.predict(data, batch_size=8, gpus=1 if torch.cuda.is_available() else 0)
        
        valid_df['COMET_QE_Score'] = model_output.scores
        valid_df.to_csv(task['output'], index=False, encoding='utf-8-sig')

        # COMET 分数通常在 0-1 之间，我们乘 100 方便对比
        avg_comet = model_output.system_score * 100
        
        final_summary.append({
            "Model / Setup": task['name'],
            "COMET-QE (SOTA)": round(avg_comet, 2)
        })
        print(f"  ✅ 平均得分: {avg_comet:.2f}")

    summary_df = pd.DataFrame(final_summary)
    print("\n\n" + "🌟"*30)
    print("  🏆 COMET-QE 机器翻译质量终极评价 (Table 4) 🏆")
    print("🌟"*30)
    print(summary_df.to_string(index=False, justify='center'))

if __name__ == "__main__":
    main()