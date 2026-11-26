import os
import json
import time
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential

# ==========================================
# 1. 核心配置参数
# ==========================================
API_KEY = "sk-xuzgxvfxoucffelrgjkixlwsfigddaklzvfokbnqhgbmvqbt"  
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL_NAME = "deepseek-ai/DeepSeek-V3"

INPUT_CSV = "idoms_1000/merged_idioms_final.csv"
OUTPUT_JSONL = "idoms_1000/english_cultural_elements.jsonl" # 注意：这里保存为英文的新文件

MAX_WORKERS = 2
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ==========================================
# 2. Prompt 模板构造 (语言改为 English)
# ==========================================
def build_prompt(idiom, lang="English"):
    system_prompt = f"You are a linguistic expert with deep knowledge of {lang} idioms, including their cultural and socio-cultural contexts."
    
    user_prompt = f"""For the given idiom/phrase, provide a detailed analysis covering the following key aspects. Ensure each point has only a brief, single-sentence description:

1. **Idiom:** - {idiom}
2. **Concepts:** Explain the basic meaning and underlying concepts of the idiom.
3. **Values:** Describe the beliefs or desirable outcomes that the idiom reflects.
4. **Situational Context:** Describe typical scenarios where the idiom is used.
5. **Historical Context:** Provide any relevant historical background influencing the idiom's usage.

Format your output EXACTLY as a JSON object with the keys: "Idiom", "Concepts", "Values", "Situational Context", "Historical Context"."""

    return system_prompt, user_prompt

# ==========================================
# 3. API 请求核心函数
# ==========================================
@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=15))
def extract_elements(idiom):
    system_prompt, user_prompt = build_prompt(idiom, lang="English")
    try:
        time.sleep(1.5)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=512
        )
        content = response.choices[0].message.content
        result = json.loads(content)
        return {"idiom": idiom, "status": "success", "data": result}
    except Exception as e:
        print(f"\n[警告] 提取 '{idiom}' 时遇到错误，准备重试... 报错信息: {str(e)}")
        raise e

# ==========================================
# 4. 主执行流程 (英文翻译拆分与去重)
# ==========================================
def main():
    print("正在加载并拆分英文翻译数据...")
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    df.rename(columns={'data': 'idiom', 'data3': 'translations'}, inplace=True)
    
    # 提取所有英文翻译，按 | 分割，并利用 set 去重
    english_idioms = set()
    for trans_str in df['translations'].dropna():
        trans_list = [t.strip() for t in str(trans_str).split('|') if t.strip()]
        english_idioms.update(trans_list)
        
    all_idioms = list(english_idioms)
    
    processed_idioms = set()
    if os.path.exists(OUTPUT_JSONL):
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        processed_idioms.add(data["idiom"])
                    except json.JSONDecodeError:
                        continue
                
    pending_idioms = [i for i in all_idioms if i not in processed_idioms]
    print(f"总计: {len(all_idioms)} 条独立英文表达 | 已处理: {len(processed_idioms)} 条 | 待处理: {len(pending_idioms)} 条")
    
    if not pending_idioms:
        print("所有英文成语已处理完毕！")
        return

    print(f"开始调用大模型 ({MODEL_NAME}) 提取英文特征...")
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as outfile:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_idiom = {executor.submit(extract_elements, idiom): idiom for idiom in pending_idioms}
            
            for future in tqdm(as_completed(future_to_idiom), total=len(pending_idioms)):
                try:
                    res = future.result()
                    if res["status"] == "success":
                        outfile.write(json.dumps(res, ensure_ascii=False) + "\n")
                        outfile.flush()
                except Exception as exc:
                    print(f"\n[严重错误] 某条数据彻底失败，跳过执行。报错: {exc}")

if __name__ == "__main__":
    main()