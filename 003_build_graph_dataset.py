import os
import json
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ==========================================
# 1. 路径配置
# ==========================================
CSV_PATH = "idoms_1000/merged_idioms_final.csv"
ZH_JSONL = "idoms_1000/idiom_cultural_elements.jsonl"
EN_JSONL = "idoms_1000/english_cultural_elements.jsonl"
OUTPUT_PT = "idoms_1000/idiom_graph_dataset.pt"

# 你之前用过的 BGE 模型，非常适合双语表征
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5" 

def load_jsonl_data(filepath):
    """加载 JSONL 并将文化特征拼接为纯文本"""
    node_dict = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            try:
                item = json.loads(line)
                idiom = item["idiom"]
                data = item["data"]
                # 将文化特征融合成一段连贯的文本
                text_feature = (
                    f"Concepts: {data.get('Concepts', '')}. "
                    f"Values: {data.get('Values', '')}. "
                    f"Situational Context: {data.get('Situational Context', '')}. "
                    f"Historical Context: {data.get('Historical Context', '')}."
                )
                node_dict[idiom] = text_feature
            except Exception as e:
                pass
    return node_dict

def main():
    print("[1] 正在加载文化特征文本...")
    zh_nodes = load_jsonl_data(ZH_JSONL)
    en_nodes = load_jsonl_data(EN_JSONL)
    
    # 构建全局节点 ID 映射
    # 中文节点 ID: 0 ~ N-1
    # 英文节点 ID: N ~ N+M-1
    zh_idioms = list(zh_nodes.keys())
    en_idioms = list(en_nodes.keys())
    
    zh_id_map = {idiom: idx for idx, idiom in enumerate(zh_idioms)}
    en_id_map = {idiom: idx + len(zh_idioms) for idx, idiom in enumerate(en_idioms)}
    
    all_texts = [zh_nodes[idiom] for idiom in zh_idioms] + [en_nodes[idiom] for idiom in en_idioms]
    
    print(f"  -> 中文节点数: {len(zh_idioms)}")
    print(f"  -> 英文节点数: {len(en_idioms)}")
    print(f"  -> 总节点数: {len(all_texts)}")

    # ----------------------------------------------------
    print("\n[2] 正在加载 Embedding 模型进行向量化 (借助你的本地显卡)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  -> 使用设备: {device}")
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    
    # 批量提取向量 (BGE-small 很快，GTX 1660Ti 大约只需要几十秒到一分钟)
    # normalize_embeddings=True 利于后续计算余弦相似度
    embeddings = model.encode(all_texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    embeddings_tensor = torch.tensor(embeddings, dtype=torch.float)

    # ----------------------------------------------------
    print("\n[3] 正在根据 CSV 构建图的连边 (Edges)...")
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df.rename(columns={'data': 'idiom', 'data3': 'translations'}, inplace=True)
    
    src_nodes = []
    dst_nodes = []
    
    for _, row in df.iterrows():
        zh_idiom = row['idiom']
        if zh_idiom not in zh_id_map: continue
        
        zh_idx = zh_id_map[zh_idiom]
        trans_list = [t.strip() for t in str(row['translations']).split('|') if t.strip()]
        
        for en_idiom in trans_list:
            if en_idiom in en_id_map:
                en_idx = en_id_map[en_idiom]
                # 构建双向边 (中文->英文, 英文->中文)
                src_nodes.extend([zh_idx, en_idx])
                dst_nodes.extend([en_idx, zh_idx])
                
    edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
    print(f"  -> 成功构建边数量 (双向): {edge_index.shape[1]}")

    # ----------------------------------------------------
    print("\n[4] 正在保存图数据集到本地...")
    graph_data = {
        "x": embeddings_tensor,       # 所有节点的特征向量
        "edge_index": edge_index,     # 节点间的连接关系
        "zh_id_map": zh_id_map,       # 字典：中文成语 -> ID
        "en_id_map": en_id_map,       # 字典：英文翻译 -> ID
        "id_to_zh": {v: k for k, v in zh_id_map.items()}, # 反向映射
        "id_to_en": {v: k for k, v in en_id_map.items()}  # 反向映射
    }
    
    torch.save(graph_data, OUTPUT_PT)
    print(f"✅ 图数据集已成功保存至: {OUTPUT_PT}")
    print("下一步我们可以直接开始训练 GraphSAGE (GNN) 模型了！")

if __name__ == "__main__":
    main()