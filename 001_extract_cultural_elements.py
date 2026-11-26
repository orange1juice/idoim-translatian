import os
import json
import time
import pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential

# ==========================================
# 1. 核心配置参数 (请在这里统一修改)
# ==========================================
# 填入你的 API Key
API_KEY = "sk-tulnwpabnhcdzeowzguegzzanfftuuwtczarvtseazpdotdd"

# API 代理地址 (如果是官方填 https://api.deepseek.com，硅基流动等第三方请填对应的 URL)
BASE_URL = "https://api.siliconflow.cn/v1"

# 模型名称 (官方为 "deepseek-chat"，硅基流动通常为 "deepseek-ai/DeepSeek-V3")
MODEL_NAME = "deepseek-ai/DeepSeek-V3"

# 输入与输出路径
INPUT_CSV = "idoms_1000/merged_idioms_final.csv"
OUTPUT_JSONL = "idoms_1000/idiom_cultural_elements.jsonl"

# 并发数设置为 2，配合 sleep 细水长流，防止触发高频拦截
MAX_WORKERS = 2

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

# ==========================================
# 2. Prompt 模板构造
# ==========================================
def build_prompt(idiom, lang="Chinese"):
    system_prompt = f"You are a linguistic expert with deep knowledge of {lang} idioms, including their cultural and socio-cultural contexts."
    
    user_prompt = f"""For the given idiom, provide a detailed analysis covering the following key aspects. Ensure each point has only a brief, single-sentence description:

1. **Idiom:** - {idiom}
2. **Concepts:** Explain the basic meaning and underlying concepts of the idiom.
3. **Values:** Describe the beliefs or desirable outcomes that the idiom reflects.
4. **Situational Context:** Describe typical scenarios where the idiom is used.
5. **Historical Context:** Provide any relevant historical background influencing the idiom's usage.

Format your output EXACTLY as a JSON object with the keys: "Idiom", "Concepts", "Values", "Situational Context", "Historical Context"."""

    return system_prompt, user_prompt

# ==========================================
# 3. API 请求核心函数 (带重试与限流)
# ==========================================
@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=15))
def extract_elements(idiom):
    system_prompt, user_prompt = build_prompt(idiom, lang="Chinese")
    try:
        # 强制休眠，控制请求频率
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
# ==========================================
# 4. 主执行流程 (防爆破 + 精准表头映射版)
# ==========================================
def main():
    print("正在加载原始数据集...")
    # 增加 utf-8-sig 编码，防止 Windows 环境下读取中文 CSV 出现乱码
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    
    # 【精准修复】直接将你的专属表头重命名为标准变量名
    df.rename(columns={'data': 'idiom', 'data3': 'translations'}, inplace=True)
    
    # 提取去重后的成语列表
    all_idioms = df['idiom'].dropna().unique().tolist()
    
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
    print(f"总计: {len(all_idioms)} 条 | 已处理: {len(processed_idioms)} 条 | 待处理: {len(pending_idioms)} 条")
    
    if not pending_idioms:
        print("所有成语已处理完毕！")
        return

    print(f"开始调用大模型 ({MODEL_NAME}) 提取文化特征...")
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