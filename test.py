import random
import csv
import datetime
import os
import random
import argparse
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_sparse import SparseTensor
from torch_geometric.datasets import Planetoid, Amazon
from torch_geometric.utils import to_undirected, add_remaining_self_loops
from tqdm import trange
from magi.loss import MultiContrastiveLoss
from magi.utils import setup_seed, get_sim, get_mask, scale, clustering
from magi.model import Model, Encoder
from util.enhance_view import EnhanceView
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from magi.utils import setup_seed


randint = random.randint(1, 1000000)  # 随机生成一个种子
setup_seed(560477)  # 设置所有相关库的随机种子，保证实验可复现 # 打印当前随机种子和参数 # 自动选择GPU或CPU
path = 'data/'  # 数据集路径
# 根据参数选择数据集
dataset = Planetoid(path, 'Cora')  # 加载Planetoid类数据集 # 加载Amazon类数据集
data = dataset[0]  # 获取图数据对象
embeddings, edge_index,labels= data.x, data.edge_index, data.y  # 节点特征、边索引、标签
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

# 假设你已有以下变量：
# embeddings: [N, d] 节点嵌入（或者使用原始特征也可）
# labels: [N] numpy array，每个节点的标签

label_a, label_b = 0, 3

# 选出这两类样本
idx_a = np.where(labels == label_a)[0]
idx_b = np.where(labels == label_b)[0]

embed_a = embeddings[idx_a]
embed_b = embeddings[idx_b]

print(f"[统计] 类 {label_a} 有 {len(idx_a)} 个节点，类 {label_b} 有 {len(idx_b)} 个节点")

# 1. 均值差异
mean_a = embed_a.mean(axis=0)
mean_b = embed_b.mean(axis=0)
diff_norm = np.linalg.norm(mean_a - mean_b)
print(f"[均值差异] L2距离 = {diff_norm:.4f}")

# 2. PCA 可视化
pca = PCA(n_components=2)
embeds_2d = pca.fit_transform(np.vstack([embed_a, embed_b]))
plt.figure(figsize=(6, 5))
plt.scatter(embeds_2d[:len(idx_a), 0], embeds_2d[:len(idx_a), 1], c='red', label=f'Label {label_a}', alpha=0.6)
plt.scatter(embeds_2d[len(idx_a):, 0], embeds_2d[len(idx_a):, 1], c='blue', label=f'Label {label_b}', alpha=0.6)
plt.legend()
plt.title("PCA: Label 0 vs 3")
plt.show()

# 3. 余弦相似度分布
sim_aa = cosine_similarity(embed_a, embed_a)
sim_bb = cosine_similarity(embed_b, embed_b)
sim_ab = cosine_similarity(embed_a, embed_b)

intra_a = sim_aa[np.triu_indices_from(sim_aa, k=1)].mean()
intra_b = sim_bb[np.triu_indices_from(sim_bb, k=1)].mean()
inter_ab = sim_ab.mean()

print(f"[余弦相似度] 类 {label_a} 内部相似度: {intra_a:.4f}")
print(f"[余弦相似度] 类 {label_b} 内部相似度: {intra_b:.4f}")
print(f"[余弦相似度] 跨类相似度: {inter_ab:.4f}")

# 4. 是否结构混淆（选做，需要你的邻接矩阵 adj）
# from scipy.sparse import load_npz
# adj = load_npz("xxx_adj.npz").tolil()
# neighbors_a = set(adj[idx_a].nonzero()[1])
# overlap = len(neighbors_a & set(idx_b))
# print(f"[结构重叠] 类 {label_a} 的邻居中，有 {overlap} 个是类 {label_b}")

# 5. 结构邻居分析（邻接矩阵需要提前准备好）
from scipy.sparse import load_npz

adj_path = "dataset/Cora/adj/v1_adj.npz"  # 修改为你的实际路径
adj = load_npz(adj_path).tolil()

# 统计每个节点的邻居标签分布
def neighbor_label_stats(idx, labels, adj):
    stats = []
    for i in idx:
        neighbors = adj.rows[i]
        if len(neighbors) == 0:
            stats.append(0)
            continue
        same_label = sum(labels[neighbors] == labels[i])
        stats.append(same_label / len(neighbors))
    return np.mean(stats)

purity_a = neighbor_label_stats(idx_a, labels, adj)
purity_b = neighbor_label_stats(idx_b, labels, adj)
print(f"[结构纯度] label {label_a} 邻居同类占比: {purity_a:.4f}")
print(f"[结构纯度] label {label_b} 邻居同类占比: {purity_b:.4f}")

# 6. 嵌入空间的局部密度与边界模糊度
from sklearn.neighbors import NearestNeighbors

def local_density_and_boundary(idx, embeds, labels, k=10):
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='cosine').fit(embeds)
    densities = []
    boundary_ratios = []
    for i in idx:
        dists, indices = nbrs.kneighbors([embeds[i]], n_neighbors=k+1)
        indices = indices[0][1:]  # 排除自己
        neighbor_labels = labels[indices]
        same = np.sum(neighbor_labels == labels[i])
        densities.append(same / k)
        boundary_ratios.append(1 - same / k)
    return np.mean(densities), np.mean(boundary_ratios)

density_a, boundary_a = local_density_and_boundary(idx_a, embeddings, labels)
density_b, boundary_b = local_density_and_boundary(idx_b, embeddings, labels)
print(f"[嵌入局部密度] label {label_a}: {density_a:.4f}, 边界模糊度: {boundary_a:.4f}")
print(f"[嵌入局部密度] label {label_b}: {density_b:.4f}, 边界模糊度: {boundary_b:.4f}")

# 7. t-SNE可视化仅label0和3
from sklearn.manifold import TSNE
embeds_2d = TSNE(n_components=2, random_state=42).fit_transform(np.vstack([embed_a, embed_b]))
plt.figure(figsize=(6, 5))
plt.scatter(embeds_2d[:len(idx_a), 0], embeds_2d[:len(idx_a), 1], c='red', label=f'Label {label_a}', alpha=0.6)
plt.scatter(embeds_2d[len(idx_a):, 0], embeds_2d[len(idx_a):, 1], c='blue', label=f'Label {label_b}', alpha=0.6)
plt.legend()
plt.title("t-SNE: Label 0 vs 3")
plt.show()

# 8. 统计两类节点的度分布
degree_a = [adj.rows[i].__len__() for i in idx_a]
degree_b = [adj.rows[i].__len__() for i in idx_b]
print(f"[度分布] label {label_a} 平均度: {np.mean(degree_a):.2f}")
print(f"[度分布] label {label_b} 平均度: {np.mean(degree_b):.2f}")

# 9. 检查两类节点的特征均值距离与全局均值距离
global_mean = embeddings.mean(axis=0)
dist_a_global = np.linalg.norm(mean_a - global_mean)
dist_b_global = np.linalg.norm(mean_b - global_mean)
print(f"[均值-全局距离] label {label_a}: {dist_a_global:.4f}, label {label_b}: {dist_b_global:.4f}")

# 10. 统计label0和3之间的直接结构连接数
cross_edges = 0
for i in idx_a:
    neighbors = adj.rows[i]
    cross_edges += np.sum(labels[neighbors] == label_b)
print(f"[结构交叉边] label {label_a} 指向 label {label_b} 的边数: {cross_edges}")
