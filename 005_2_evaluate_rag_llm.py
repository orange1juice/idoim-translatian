import os
# 【防御 1】：强行屏蔽本地代理，防止被 VPN 拦截！
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''
os.environ['ALL_PROXY'] = ''

# 【防御 2】：开启纯离线模式！禁止去网上验证 BGE 模型，瞬间加载！
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import time
import torch
import pandas as pd
import requests  
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch_geometric.nn import GATConv
from tenacity import retry, stop_after_attempt, wait_exponential

# ==========================================
# 1. 核心配置参数
# ==========================================
API_KEY = "sk-7KRw4IY5cxP11GvvFH5h7xuZNbk8waC60vrwFRvaa42ePuia"  
BASE_URL = "https://yq66.ai/v1/chat/completions" 
MODEL_NAME = "deepseek-v4-flash" 
EMBEDDING_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

CSV_PATH = "idoms_1000/merged_idioms_final.csv"
ZH_JSONL = "idoms_1000/idiom_cultural_elements.jsonl"
EN_JSONL = "idoms_1000/english_cultural_elements.jsonl"
DATASET_PATH = "idoms_1000/idiom_graph_dataset.pt"
GNN_MODEL_PATH = "idoms_1000/gnn_model.pth"
TEST_SET_JSON = "idoms_1000/generated_test_set.json" 
RESULTS_CSV = "idoms_1000/final_translation_results2.csv"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. Context-Aware GAT 类 (已修复“枢纽效应”)
# ==========================================
class ContextAwareGAT(torch.nn.Module):
    def __init__(self, in_channels, heads=4):
        super().__init__()
        self.gat = GATConv(in_channels, in_channels, heads=heads, concat=False)
        self.context_gate = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.LayerNorm(in_channels),
            nn.ReLU(),
            nn.Dropout(0.1), # 【新增】：防止死记硬背
            nn.Linear(in_channels, in_channels)
        )

    def forward(self, x, edge_index):
        h = self.gat(x, edge_index)
        # 【修改】：残差提至 0.3，死死保住成语原意
        z_static = x + 0.3 * F.relu(h) 
        return F.normalize(z_static, p=2, dim=-1)

    def compute_dynamic_score(self, z_zh, z_en, context_emb=None):
        if context_emb is not None:
            fusion_input = torch.cat([z_zh, context_emb], dim=-1)
            z_zh_dynamic = self.context_gate(fusion_input)
            # 【修改】：语境干预降至 0.05，让语境只做微调，杜绝“花前月下”满天飞
            z_zh_final = F.normalize(z_zh + 0.05 * z_zh_dynamic, p=2, dim=-1)
        else:
            z_zh_final = z_zh
        return (z_zh_final * z_en).sum(dim=-1)

# ==========================================
# 3. 初始化模型与映射表
# ==========================================
print("正在加载 BGE 向量模型 (已开启纯离线秒级加载)...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME).to(device)

print("正在构建节点 ID 映射表...")
zh_id_map, en_id_map = {}, {}
node_count = 0
with open(ZH_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            item = json.loads(line)
            if item["idiom"] not in zh_id_map:
                zh_id_map[item["idiom"]] = node_count
                node_count += 1
with open(EN_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            item = json.loads(line)
            if item["idiom"] not in en_id_map:
                en_id_map[item["idiom"]] = node_count
                node_count += 1

print("正在加载 GNN 模型与图数据...")
graph_data = torch.load(DATASET_PATH, map_location=device)
gnn_model = ContextAwareGAT(in_channels=graph_data['x'].size(1)).to(device)
gnn_model.load_state_dict(torch.load(GNN_MODEL_PATH, map_location=device))
gnn_model.eval()

# ==========================================
# 4. 底层 API 请求引擎
# ==========================================
def call_deepseek_api(system_prompt, user_prompt, temperature=0.3):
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
        "temperature": temperature
    }

    response = requests.post(BASE_URL, json=payload, headers=headers, timeout=40)
    
    if response.status_code != 200:
        raise Exception(f"HTTP 错误 {response.status_code}: {response.text}")
        
    res_data = response.json()
    if "choices" not in res_data:
        raise Exception(f"API 返回格式异常: {res_data}")
        
    return res_data["choices"][0]["message"]["content"]

# ==========================================
# 5. 特征提取与翻译 (挂载重试与保底机制)
# ==========================================
# 注意：这里不再使用 @retry，改为内部循环控制，实现“优雅降级”
def extract_feature_with_llm(idiom):
    time.sleep(1.0)
    sys_prompt = "You are a linguistic expert. Output ONLY valid JSON, no markdown formatting."
    user_prompt = f"""Provide a JSON analysis for the Chinese idiom '{idiom}'. 
You MUST use exactly these keys: "Concepts", "Values", "Situational_Context", "Historical_Context". Format strictly as JSON."""
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            content = call_deepseek_api(sys_prompt, user_prompt, temperature=0.1)
            content = content.replace('```json', '').replace('```', '').strip()
            
            if '{' in content and '}' in content:
                content = content[content.find('{'):content.rfind('}')+1]
                
            data = json.loads(content)
            data_lower = {k.lower(): str(v) for k, v in data.items()}
            
            c = data_lower.get('concepts', '')
            v = data_lower.get('values', '')
            sc = data_lower.get('situational_context', data_lower.get('situational context', ''))
            hc = data_lower.get('historical_context', data_lower.get('historical context', ''))
            
            return f"Concepts: {c}. Values: {v}. Context: {sc}. History: {hc}."
            
        except Exception as e:
            print(f"\n  [警告] 特征提取尝试 {attempt+1} 失败... ({str(e)[:50]})")
            time.sleep(2)
            
    print(f"\n  [跳过] 无法提取 '{idiom}' 的特征，API 持续异常，使用空特征继续。")
    return "Concepts: . Values: . Context: . History: ."

def retrieve_candidates_dynamic(idiom, sentence_context, top_k=8):
    if idiom not in zh_id_map: return ["(No Candidates)"]
    zh_idx = zh_id_map[idiom]
    
    # 【修复点】：显式开启 normalize_embeddings=True 确保尺度对齐
    sentence_emb = embedding_model.encode(sentence_context, convert_to_tensor=True, normalize_embeddings=True).to(device)
    
    with torch.no_grad():
        z = gnn_model(graph_data['x'].to(device), graph_data['edge_index'].to(device))
        z_zh = z[zh_idx].unsqueeze(0)
        sentence_emb = sentence_emb.unsqueeze(0)
        en_indices = list(en_id_map.values())
        z_en_all = z[en_indices]
        
        scores = gnn_model.compute_dynamic_score(z_zh.expand_as(z_en_all), z_en_all, sentence_emb.expand_as(z_en_all))
        topk_indices = torch.topk(scores, k=min(top_k, len(en_indices))).indices.cpu().numpy()
        
    en_keys = list(en_id_map.keys())
    en_vals = list(en_id_map.values())
    candidates = [en_keys[en_vals.index(en_indices[i])] for i in topk_indices]
    
    return candidates

@retry(stop=stop_after_attempt(8), wait=wait_exponential(multiplier=2, min=3, max=30))
def final_translation(sentence, candidates):
    time.sleep(1.5)
    sys_prompt = "You are a master bilingual translator."
    candidates_str = ", ".join(candidates)
    user_prompt = f"""Please translate the following Chinese sentence into highly native English:
Chinese Sentence: "{sentence}"

GNN Suggested Idioms/Slangs: [{candidates_str}]

Requirements:
1. You MUST select and seamlessly integrate at least one of the suggested idioms/slangs above if they fit the context.
2. Adapt the tense and grammar of the chosen idiom to fit the sentence perfectly.
3. Output ONLY the final English translation. Do not include any explanations or quotes around the sentence."""

    try:
        content = call_deepseek_api(sys_prompt, user_prompt, temperature=0.3)
        return content.strip()
    except Exception as e:
        print(f"\n  [警告] 最终翻译 API 异常，准备休眠重试... ({str(e)[:80]})")
        raise e

# ==========================================
# 6. 主执行管线
# ==========================================
def main():
    print(f"\n正在加载测试集: {TEST_SET_JSON}")
    with open(TEST_SET_JSON, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    processed_count = 0
    final_results = []
    if os.path.exists(RESULTS_CSV):
        try:
            df_out = pd.read_csv(RESULTS_CSV)
            if not df_out.empty:
                processed_count = len(df_out)
                print(f"💡 发现断点记录！已处理 {processed_count} 条，将从第 {processed_count + 1} 条继续...")
                final_results = df_out.to_dict('records')
        except pd.errors.EmptyDataError:
            print("💡 发现空的残留结果文件，将重新开始处理...")

    print("\n" + "="*60)
    print("🚀 开始 动态语境感知 RAG-LLM 大规模评估测试 🚀")
    print("="*60)

    for idx, case in enumerate(test_cases):
        if idx < processed_count:
            continue
            
        idiom = case.get('idiom', '')
        sentence = case.get('sentence', '')
        if not sentence or not idiom: continue
        
        print(f"\n[{idx+1}/{len(test_cases)}] 源句: {sentence}")
        try:
            _ = extract_feature_with_llm(idiom)
            candidates = retrieve_candidates_dynamic(idiom, sentence_context=sentence)
            translation = final_translation(sentence, candidates)
            
            print(f"  > 动态 GNN 候选: {', '.join(candidates)}")
            print(f"  ✨ 最终翻译: {translation}")
            
            final_results.append({
                "Idiom": idiom,
                "Chinese_Sentence": sentence,
                "GNN_Candidates": " | ".join(candidates),
                "Final_English_Translation": translation
            })
            pd.DataFrame(final_results).to_csv(RESULTS_CSV, index=False, encoding='utf-8-sig')
                
        except Exception as e:
            print(f"  [❌] 该句处理彻底失败: {e}")
            
    print(f"\n🎉 动态评估测试结束！终极结果已保存至: {RESULTS_CSV}")

if __name__ == "__main__":
    main()