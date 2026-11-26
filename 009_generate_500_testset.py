import os
import json
import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['ALL_PROXY'] = ''

API_KEY = "sk-7KRw4IY5cxP11GvvFH5h7xuZNbk8waC60vrwFRvaa42ePuia"  
BASE_URL = "https://yq66.ai/v1/chat/completions" 
MODEL_NAME = "deepseek-v4-flash" 

DICT_CSV = "idoms_1000/merged_idioms_final.csv"
OUT_JSON = "idoms_1000/generated_test_set_500.json"

def call_api(idiom):
    sys_prompt = "你是一个语料库构建专家。"
    user_prompt = f"请造一个包含成语【{idiom}】的中文长句。要求：语境复杂，带有一定的情感倾向或背景噪声（如压力、困难、喜悦、商业竞争等），长度在30-50字之间。请只输出句子本身，不要任何标点和多余解释。"
    
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": MODEL_NAME, "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}], "temperature": 0.5}
    
    response = requests.post(BASE_URL, json=payload, headers=headers, timeout=(15, 60))
    if response.status_code != 200: raise Exception(f"HTTP Error {response.status_code}")
    return response.json()["choices"][0]["message"]["content"].strip()

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=2, max=20))
def generate_sentence(idiom):
    return call_api(idiom)

def main():
    print("🚀 正在加载字典并抽取 500 个成语...")
    df = pd.read_csv(DICT_CSV)
    
    # 随机抽取 500 个（固定 random_state 保证每次抽的一样）
    sampled_df = df.sample(n=500, random_state=42) 
    idioms = sampled_df['data'].tolist()

    # 断点续传逻辑
    test_set = []
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, 'r', encoding='utf-8') as f:
            test_set = json.load(f)
            
    completed_idioms = {item['idiom'] for item in test_set}

    print(f"📦 已完成 {len(completed_idioms)}/500，开始生成复杂语境...")
    for idx, idiom in enumerate(idioms):
        if idiom in completed_idioms: continue
            
        print(f"  [{idx+1}/500] 正在生成语境: {idiom}")
        try:
            sentence = generate_sentence(idiom)
            test_set.append({"idiom": idiom, "sentence": sentence})
            
            # 实时保存
            with open(OUT_JSON, 'w', encoding='utf-8') as f:
                json.dump(test_set, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"    [!] {idiom} 生成失败: {e}")

    print("\n✅ 500条测试集生成完毕！已保存至 generated_test_set_500.json")

if __name__ == "__main__":
    main()