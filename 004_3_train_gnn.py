import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from sklearn.metrics import roc_auc_score
import numpy as np

# ==========================================
# 1. 配置参数
# ==========================================
DATASET_PATH = "idoms_1000/idiom_graph_dataset.pt"
MODEL_SAVE_PATH = "idoms_1000/causal_gnn_model.pth" 

NUM_CONFOUNDERS = 8  # 【新增】：全局因果混淆因子数量
EPOCHS = 100
LR = 5e-5
PATIENCE = 20

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 正在启动 Causal-GNN 训练管线 | 运行设备: {device}")

# ==========================================
# 2. 核心创新一：因果语境后门调整模块
# ==========================================
class CausalContextFusion(nn.Module):
    def __init__(self, in_channels, num_confounders):
        super().__init__()
        self.num_confounders = num_confounders
        
        # 🌟 构建全局混淆因子字典 (Z 集合，模型会自动学习 8 种干扰语境原型)
        self.confounder_dict = nn.Parameter(torch.Tensor(num_confounders, in_channels))
        nn.init.xavier_uniform_(self.confounder_dict)

        # 🌟 混淆因子注意力计算 P(z|C)
        self.confounder_attention = nn.Sequential(
            nn.Linear(in_channels, num_confounders),
            nn.Softmax(dim=-1)
        )

        # 具体的特征融合网络 f(X, C, z)
        self.fusion_network = nn.Sequential(
            nn.Linear(in_channels * 3, in_channels),
            nn.LayerNorm(in_channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(in_channels, in_channels)
        )

    def forward(self, z_zh, context_emb):
        batch_size = z_zh.size(0)
        
        # 1. 识别当前语境的混淆分布
        z_probs = self.confounder_attention(context_emb)

        causal_features = torch.zeros_like(z_zh)

        # 2. 核心数学：后门调整 (消除虚假相关)
        for i in range(self.num_confounders):
            zk = self.confounder_dict[i].unsqueeze(0).expand(batch_size, -1)
            fusion_input = torch.cat([z_zh, context_emb, zk], dim=-1)
            specific_feature = self.fusion_network(fusion_input)
            
            # 按概率分布加权求和，抵消单一极值情绪语境的过度干扰
            prob_zk = z_probs[:, i].unsqueeze(1)
            causal_features += prob_zk * specific_feature

        # 3. 注入因果安全特征
        z_zh_causal = F.normalize(z_zh + 0.1 * causal_features, p=2, dim=-1)
        return z_zh_causal

# ==========================================
# 3. 核心创新二：引入因果引擎的 Causal-GAT
# ==========================================
class CausalAwareGAT(torch.nn.Module):
    def __init__(self, in_channels, heads=4, num_confounders=NUM_CONFOUNDERS):
        super().__init__()
        # 保留你原有的 PyG GATConv
        self.gat = GATConv(in_channels, in_channels, heads=heads, concat=False)
        # 用因果融合模块替换掉原本粗糙的 MLP 拼接
        self.causal_fusion = CausalContextFusion(in_channels, num_confounders)

    def forward(self, x, edge_index):
        # 阶段一：静态知识聚合 (保留原有优势)
        h = self.gat(x, edge_index)
        z_static = x + 0.3 * F.relu(h) 
        return F.normalize(z_static, p=2, dim=-1)

    def compute_dynamic_score(self, z_zh, z_en, context_emb=None):
        # 阶段二：动态因果门控
        if context_emb is not None:
            # 直接调用我们的因果大脑进行去偏融合
            z_zh_final = self.causal_fusion(z_zh, context_emb)
        else:
            z_zh_final = z_zh
            
        # 阶段三：空间点积打分
        return (z_zh_final * z_en).sum(dim=-1)

# ==========================================
# 4. 辅助评估函数 (引入分块处理防 OOM)
# ==========================================
def evaluate(model, z, pos_edges, num_zh, total_nodes, batch_size=1024):
    model.eval()
    pos_preds, neg_preds = [], []
    
    with torch.no_grad(): # 验证阶段不保存梯度，显存占用骤降
        for i in range(0, pos_edges.size(1), batch_size):
            batch_pos = pos_edges[:, i:i+batch_size]
            
            pos_score = model.compute_dynamic_score(z[batch_pos[0]], z[batch_pos[1]])
            fake_dst = torch.randint(num_zh, total_nodes, (batch_pos.size(1),), device=device)
            neg_score = model.compute_dynamic_score(z[batch_pos[0]], z[fake_dst])
            
            pos_preds.append(pos_score)
            neg_preds.append(neg_score)
            
        preds = torch.cat(pos_preds + neg_preds).cpu().numpy()
        labels = torch.cat([torch.ones(sum(len(p) for p in pos_preds)), 
                            torch.zeros(sum(len(n) for n in neg_preds))]).cpu().numpy()
        return roc_auc_score(labels, preds)

# ==========================================
# 5. 主执行流程 (引入边缘批次训练)
# ==========================================
def main():
    print("[1] 正在加载图数据集...")
    graph_data = torch.load(DATASET_PATH, map_location=device)
    x = graph_data['x'].to(device)
    edge_index = graph_data['edge_index'].to(device)
    
    total_nodes = x.size(0)
    num_zh = 4531 
    if num_zh >= total_nodes:
        num_zh = total_nodes // 2 

    print("[2] 正在划分数据集 (80% Train, 10% Val, 10% Test)...")
    num_edges = edge_index.size(1)
    perm = torch.randperm(num_edges)
    train_end = int(0.8 * num_edges)
    val_end = int(0.9 * num_edges)
    
    train_edge_index = edge_index[:, perm[:train_end]]
    val_pos = edge_index[:, perm[train_end:val_end]]
    test_pos = edge_index[:, perm[val_end:]]

    print("[3] 初始化 Causal-Aware GAT 模型...")
    in_channels = x.size(1)
    model = CausalAwareGAT(in_channels=in_channels, heads=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.MarginRankingLoss(margin=0.4)

    best_val_auc = 0.0
    patience_counter = 0
    EDGE_BATCH_SIZE = 1024 # 🛡️ 核心修复：6GB 显存的安全吞吐量

    print("[4] 开始训练 (自监督模拟语境 + 因果对抗学习)...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        
        # 每一轮打乱训练边的顺序
        edge_perm = torch.randperm(train_edge_index.size(1), device=device)
        shuffled_edges = train_edge_index[:, edge_perm]
        
        # 🛡️ 核心修复：将几万条边切分成 1024 条一批的小块，逐块击破
        for i in range(0, shuffled_edges.size(1), EDGE_BATCH_SIZE):
            optimizer.zero_grad()
            batch_edges = shuffled_edges[:, i:i+EDGE_BATCH_SIZE]
            
            # 1. 前向传播提取底层特征 (GAT 层极为轻量，每批次重算一次保证梯度连贯)
            z = model(x, train_edge_index)
            
            # 2. 模拟语境加噪 (仅针对当前小批次)
            noise = torch.randn_like(x[batch_edges[0]]) * 0.05
            simulated_context = F.normalize(x[batch_edges[0]] + noise, p=2, dim=-1)
            
            # 3. 动态因果打分
            pos_score = model.compute_dynamic_score(z[batch_edges[0]], z[batch_edges[1]], simulated_context)
            fake_dst = torch.randint(num_zh, total_nodes, (batch_edges.size(1),), device=device)
            neg_score = model.compute_dynamic_score(z[batch_edges[0]], z[fake_dst], simulated_context)
            
            # 4. 计算损失并释放当前批次的计算图
            target = torch.ones_like(pos_score)
            loss = criterion(pos_score, neg_score, target)
            loss.backward()
            
            # 【保驾护航】增加梯度裁剪，防止因果网络初期的梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            total_loss += loss.item()
            
        # 计算当前 Epoch 的平均 Loss
        avg_loss = total_loss / (shuffled_edges.size(1) / EDGE_BATCH_SIZE)
        
        # 5. 验证模型
        val_auc = evaluate(model, z, val_pos, num_zh, total_nodes, batch_size=EDGE_BATCH_SIZE)
        test_auc = evaluate(model, z, test_pos, num_zh, total_nodes, batch_size=EDGE_BATCH_SIZE)
            
        if epoch % 5 == 0 or epoch == 1:
            dict_norm = torch.norm(model.causal_fusion.confounder_dict).item()
            print(f"Epoch {epoch:03d} | Loss: {avg_loss:.4f} | Val AUC: {val_auc:.4f} | Test AUC: {test_auc:.4f} | Causal Dict Norm: {dict_norm:.3f}")
            
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
        else:
            patience_counter += 1
            
        if patience_counter >= PATIENCE:
            print(f"\n⚠️ 触发早停！连续 {PATIENCE} 轮验证集无提升。")
            break

    print(f"\n✅ 训练结束！最终最佳 Val AUC: {best_val_auc:.4f}")
    print(f"✅ 因果模型权重已安全保存至: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()