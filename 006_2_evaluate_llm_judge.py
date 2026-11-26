import os
import json
import time
import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

# 强行屏蔽本地代理
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['ALL_PROXY'] = ''

# ==========================================
# 1. 核心配置参数
# ==========================================
API_KEY = "sk-7KRw4IY5cxP11GvvFH5h7xuZNbk8waC60vrwFRvaa42ePuia"  
BASE_URL = "https://yq66.ai/v1/chat/completions" 
MODEL_NAME = "deepseek-v4-flash" 

# 注意这里的输入文件，用你刚刚跑出来的结果文件
INPUT_CSV = "idoms_1000/final_translation_results2.csv"
OUTPUT_CSV = "idoms_1000/llm_judge_evaluation2.csv"

# ==========================================
# 2. LLM 裁判引擎
# ==========================================
def call_deepseek_judge(system_prompt, user_prompt):
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.1 # 裁判需要极其冷静和客观，低温度
    }

    response = requests.post(BASE_URL, json=payload, headers=headers, timeout=40)
    if response.status_code != 200:
        raise Exception(f"HTTP 错误 {response.status_code}")
    
    return response.json()["choices"][0]["message"]["content"]

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=20))
def evaluate_translation(chinese_sentence, english_translation):
    sys_prompt = "You are an expert bilingual judge evaluating machine translation quality. Output ONLY valid JSON."
    
    # 【修复点】：彻底抛弃容易导致编辑器解析崩溃的多行 f-string，改用安全的标准拼接
    prompt_lines = [
        "Evaluate the following translation.",
        f"Chinese Source: \"{chinese_sentence}\"",
        f"English Translation: \"{english_translation}\"",
        "",
        "Score the translation strictly from 1 to 5 (1=Terrible, 5=Perfect) on these three criteria:",
        "1. Adequacy: Does it accurately preserve the original Chinese meaning?",
        "2. Fluency: Is the English grammatically correct, natural, and native-sounding?",
        "3. Idiomaticity: Does it effectively use idiomatic expressions without sounding forced?",
        "",
        "Output your evaluation strictly in this JSON format:",
        '{"Adequacy": 5, "Fluency": 5, "Idiomaticity": 5, "Reason": "Brief explanation here"}'
    ]
    user_prompt = "\n".join(prompt_lines)

    try:
        content = call_deepseek_judge(sys_prompt, user_prompt)
        
        # 激进清理可能存在的 Markdown 标记
        content = content.replace('```json', '').replace('```', '').strip()
        if '{' in content and '}' in content:
            content = content[content.find('{'):content.rfind('}')+1]
            
        return json.loads(content)
        
    except Exception as e:
        print(f"  [警告] 打分 API 异常，重试中... ({str(e)[:40]})")
        raise e

# ==========================================
# 3. 主执行流程
# ==========================================
def main():
    print(f"正在加载翻译结果: {INPUT_CSV}")
    
    if not os.path.exists(INPUT_CSV):
        print(f"❌ 找不到文件 {INPUT_CSV}，请检查路径是否正确！")
        return
        
    df = pd.read_csv(INPUT_CSV)
    evaluations = []
    
    print("\n" + "="*50)
    print("🚀 开始 LLM-as-a-Judge 无参考自动化打分 🚀")
    print("="*50)
    
    for idx, row in df.iterrows():
        source = row['Chinese_Sentence']
        translation = row['Final_English_Translation']
        
        print(f"\n[{idx+1}/{len(df)}] 正在评估...")
        try:
            eval_result = evaluate_translation(source, translation)
            
            # 记录数据
            eval_result['Chinese_Sentence'] = source
            eval_result['Final_English_Translation'] = translation
            eval_result['GNN_Candidates'] = row.get('GNN_Candidates', '')
            evaluations.append(eval_result)
            
            print(f"  ✨ 得分 -> 语义(Adequacy): {eval_result.get('Adequacy')}/5 | 流畅(Fluency): {eval_result.get('Fluency')}/5 | 俚语(Idiomaticity): {eval_result.get('Idiomaticity')}/5")
            print(f"  💡 评语: {eval_result.get('Reason')}")
            
        except Exception as e:
            print(f"  [❌] 打分彻底失败，跳过。错误: {e}")
            evaluations.append({
                "Chinese_Sentence": source,
                "Final_English_Translation": translation,
                "GNN_Candidates": row.get('GNN_Candidates', ''),
                "Adequacy": 0, "Fluency": 0, "Idiomaticity": 0, "Reason": "Error"
            })
            
    eval_df = pd.DataFrame(evaluations)
    
    # 汇总平均分 (排除打分失败的 0 分项)
    valid_evals = eval_df[eval_df['Adequacy'] > 0]
    avg_adequacy = valid_evals['Adequacy'].mean() if not valid_evals.empty else 0
    avg_fluency = valid_evals['Fluency'].mean() if not valid_evals.empty else 0
    avg_idiom = valid_evals['Idiomaticity'].mean() if not valid_evals.empty else 0
    
    print("\n" + "="*50)
    print("📊 综合评估报告汇总 (满分 5.0)")
    print("="*50)
    print(f"平均语义保留度 (Adequacy):    {avg_adequacy:.2f}")
    print(f"平均表达流畅度 (Fluency):     {avg_fluency:.2f}")
    print(f"平均成语地道度 (Idiomaticity): {avg_idiom:.2f}")
    print(f"\n🎉 详细打分与评语已保存至: {OUTPUT_CSV}")
    
    # 调整列的顺序，让表格更好看
    cols = ['Chinese_Sentence', 'GNN_Candidates', 'Final_English_Translation', 'Adequacy', 'Fluency', 'Idiomaticity', 'Reason']
    eval_df = eval_df[cols]
    eval_df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')

if __name__ == "__main__":
    main()