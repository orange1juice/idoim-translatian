import pandas as pd
import sacrebleu
from rouge_score import rouge_scorer
import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score

# 首次运行需要下载 NLTK 的相关依赖库
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# ==========================================
# 1. 核心配置
# ==========================================
# 读取刚才跑出来的短语级结果表
INPUT_CSV = "idoms_1000/phrase_level_evaluation.csv"
OUTPUT_CSV = "idoms_1000/phrase_metrics_full_report.csv"

def main():
    print(f"📥 正在加载短语数据: {INPUT_CSV}")
    try:
        df = pd.read_csv(INPUT_CSV)
    except FileNotFoundError:
        print(f"❌ 找不到文件 {INPUT_CSV}，请确保上一步的脚本已经成功运行。")
        return

    # 过滤掉提取失败或没有标准答案的行
    valid_df = df.dropna(subset=['Extracted_LLM_Phrase', 'Dictionary_Standard_Translation']).copy()
    valid_df = valid_df[valid_df['Extracted_LLM_Phrase'].str.strip() != ""]

    if valid_df.empty:
        print("❌ 没有有效的短语数据可以评估。")
        return

    preds = valid_df['Extracted_LLM_Phrase'].astype(str).tolist()
    refs = valid_df['Dictionary_Standard_Translation'].astype(str).tolist()

    print(f"\n🚀 开始计算 {len(preds)} 个成语片段的传统客观指标...\n" + "-"*40)

    # ==========================================
    # 2. 计算传统指标
    # ==========================================
    
    # 2.1 SacreBLEU (精确字面匹配)
    print("正在计算 SacreBLEU...")
    # sacrebleu 要求的参考答案格式是 List of Lists
    bleu = sacrebleu.corpus_bleu(preds, [refs])
    
    # 2.2 ROUGE-L (最长公共子序列)
    print("正在计算 ROUGE-L...")
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    rouge_l_scores = [scorer.score(ref, pred)['rougeL'].fmeasure for ref, pred in zip(refs, preds)]
    avg_rouge_l = (sum(rouge_l_scores) / len(rouge_l_scores)) * 100

    # 2.3 METEOR (考虑了同义词和词根还原)
    print("正在计算 METEOR...")
    meteor_scores = []
    for ref, pred in zip(refs, preds):
        # NLTK meteor 要求输入分词后的 list
        ref_tokens = word_tokenize(ref.lower())
        pred_tokens = word_tokenize(pred.lower())
        score = meteor_score([ref_tokens], pred_tokens)
        meteor_scores.append(score)
    avg_meteor = (sum(meteor_scores) / len(meteor_scores)) * 100

    # ==========================================
    # 3. 汇总与导出
    # ==========================================
    
    # 将传统指标的单项得分也写回表格中，方便你挑 Case
    valid_df['Phrase_ROUGE_L'] = [round(score * 100, 2) for score in rouge_l_scores]
    valid_df['Phrase_METEOR'] = [round(score * 100, 2) for score in meteor_scores]

    print("\n" + "="*50)
    print("📊 短语级传统匹配指标汇总 (Lexical Phrase Metrics)")
    print("="*50)
    print(f"SacreBLEU 得分: {bleu.score:.2f}  (字面精准匹配，预期极低)")
    print(f"ROUGE-L 得分:   {avg_rouge_l:.2f}  (结构与子序列匹配)")
    print(f"METEOR 得分:    {avg_meteor:.2f}  (带同义词映射的匹配，预期稍高)")
    print("="*50)
    
    # 获取一下之前算出来的 BERTScore 平均值做个对比
    if 'Phrase_BERTScore_F1' in valid_df.columns:
        avg_bert = valid_df['Phrase_BERTScore_F1'].mean()
        print(f"✨ 深度语义对比 (BERTScore): {avg_bert:.2f}")

    valid_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print(f"\n🎉 完整的单项指标明细已保存至: {OUTPUT_CSV}")
    print("💡 论文写作思路: 你可以画一张柱状图，展示 BLEU 的低分与 BERTScore 的高分形成的巨大剪刀差，以凸显 RAG 意译的灵活性。")

if __name__ == "__main__":
    main()