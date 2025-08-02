import csv
import datetime
import os
import random
import argparse
import geomloss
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
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import torch.nn as nn

parser = argparse.ArgumentParser()
parser.add_argument('--verbose', type=bool, default=True, help='')
parser.add_argument('--runs', type=int, default=1, help='runs')

# dataset para
parser.add_argument('--dataset', type=str, default='Cora')

# model para
parser.add_argument('--hidden', type=str, default='512', help='GNN encoder')
parser.add_argument('--projection', type=str, default='', help='Projection')

# sample para
parser.add_argument('--wt', type=int, default=100,
                    help='number of random walks')
parser.add_argument('--wl', type=int, default=2, help='depth of random walks')
parser.add_argument('--tau', type=float, default=0.3, help='temperature')

# learning para
parser.add_argument('--dropout', type=float, default=0.1, help='')
parser.add_argument('--lr', type=float, default=0.0005, help='learning rate')
parser.add_argument('--wd', type=float, default=1e-3, help='weight decay')
parser.add_argument('--epochs', type=int, default=400)
parser.add_argument('--ns', type=float, default=0.5, help='')
args = parser.parse_args()
def calc_pair_accuracy(mask, y, name=""):
    # mask: SparseTensor，y: torch.Tensor [N]
    row = mask.storage.row()
    col = mask.storage.col()
    y = y.cpu()
    same_class = (y[row] == y[col]).float()
    acc = same_class.mean().item()
    print(f"{name} 样本对数量: {row.numel()}, 同类率: {acc:.4f}")
    return acc
def mask_intersection(mask1, mask2):
    """
    计算两个SparseTensor掩码的(row, col)交集，返回新的SparseTensor。
    权重全部为1.0。
    """
    idx1 = set(zip(mask1.storage.row().tolist(), mask1.storage.col().tolist()))
    idx2 = set(zip(mask2.storage.row().tolist(), mask2.storage.col().tolist()))
    inter_idx = idx1 & idx2
    if len(inter_idx) == 0:
        return None
    rows, cols = zip(*inter_idx)
    rows = torch.LongTensor(rows)
    cols = torch.LongTensor(cols)
    values = torch.ones(len(rows))
    return SparseTensor(row=rows, col=cols, value=values, sparse_sizes=mask1.sizes())
def improved_prototype_initialization(embeddings, n_clusters, strategy='kmeans++'):
    """改进的原型初始化策略"""
    if strategy == 'kmeans++':
        # 使用KMeans++初始化，避免原型过于相似
        from sklearn.cluster import KMeans
        embeddings_np = embeddings.detach().cpu().numpy()
        kmeans = KMeans(n_clusters=n_clusters, init='k-means++', n_init=20, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings_np)
        prototypes = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
        
        # 额外的原型分散化处理
        proto_sim = F.cosine_similarity(prototypes.unsqueeze(1), prototypes.unsqueeze(0), dim=2)
        proto_sim.fill_diagonal_(0)
        
        # 如果初始原型仍然过于相似，添加噪声
        if proto_sim.abs().mean() > 0.6:
            noise = torch.randn_like(prototypes) * 0.1
            prototypes = F.normalize(prototypes + noise, dim=1)
            
    return prototypes, cluster_labels

def adaptive_prototype_update(prototypes, embeddings, assignments, epoch, momentum=0.9):
    """自适应原型更新"""
    with torch.no_grad():
        # 计算新的原型中心
        weighted_sum = torch.matmul(assignments.T, embeddings)
        weights_sum = assignments.sum(dim=0, keepdim=True).T
        weights_sum = torch.clamp(weights_sum, min=1e-8)
        new_centers = weighted_sum / weights_sum
        
        # 自适应动量：早期更激进，后期更保守
        if epoch < 100:
            effective_momentum = momentum * 0.7  # 更激进的更新
        elif epoch < 300:
            effective_momentum = momentum * 0.9
        else:
            effective_momentum = momentum
            
        # EMA更新
        prototypes.data = effective_momentum * prototypes.data + (1 - effective_momentum) * new_centers
        
        # 原型正交化处理（防止塌陷）
        if epoch % 10 == 0:
            prototypes.data = orthogonalize_prototypes(prototypes.data)

def orthogonalize_prototypes(prototypes):
    """原型正交化，防止塌陷"""
    # 使用Gram-Schmidt正交化
    U, S, V = torch.svd(prototypes.T)
    # 保持原始尺度信息
    scale = prototypes.norm(dim=1).mean()
    orthogonal_prototypes = (U[:, :prototypes.size(0)] * scale).T
    return F.normalize(orthogonal_prototypes, dim=1)

class PrototypeLayer(nn.Module):
    """高效的动态原型层，完全基于矩阵运算"""
    def __init__(self, n_prototypes, embed_dim, temperature=0.1):
        super().__init__()
        self.n_prototypes = n_prototypes
        self.temperature = temperature
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, embed_dim))
        nn.init.xavier_uniform_(self.prototypes)
        
    def forward(self, x, mode='soft'):
        """
        x: [N, d] 节点嵌入
        返回: assignments [N, C], similarities [N, C]
        """
        # 批量归一化和相似度计算
        x_norm = F.normalize(x, dim=1)  # [N, d]
        proto_norm = F.normalize(self.prototypes, dim=1)  # [C, d]
        similarities = torch.matmul(x_norm, proto_norm.T)  # [N, C]
        
        if mode == 'soft':
            assignments = F.softmax(similarities / self.temperature, dim=1)
        else:
            assignments = F.one_hot(similarities.argmax(dim=1), self.n_prototypes).float()
            
        return assignments, similarities


def multi_stage_training_strategy(epoch, model, prototype_layer, out, adj_dense, assignments):
    """多阶段训练策略"""
    
    # 阶段1：特征学习阶段 (epoch 1-100)
    if epoch <= 100:
        # 只进行对比学习，不使用原型
        prototype_weight = 0.0
        diversity_weight = 0.0
        structure_weight = 0.0
        
    # 阶段2：原型引入阶段 (epoch 101-250)
    elif epoch <= 250:
        # 逐渐引入原型约束
        prototype_weight = min(5.0, (epoch - 100) / 30.0)  # 逐渐增加
        diversity_weight = 1.0
        structure_weight = 0.0
        
    # 阶段3：结构对齐阶段 (epoch 251-400)
    elif epoch <= 400:
        prototype_weight = 8.0
        diversity_weight = 2.0
        structure_weight = min(3.0, (epoch - 250) / 50.0)  # 逐渐增加
        
    # 阶段4：精细调优阶段 (epoch 401+)
    else:
        prototype_weight = 10.0
        diversity_weight = 3.0
        structure_weight = 5.0
        
        # 加入熵正则化，鼓励确定性分配
        entropy_loss = compute_assignment_entropy_loss(assignments, target_entropy='low')
        return prototype_weight, diversity_weight, structure_weight, entropy_loss
    
    return prototype_weight, diversity_weight, structure_weight, 0.0



def compute_gromov_wasserstein_loss_efficient(node_embeddings, prototypes, adj_matrix, reg=0.1):
    """
    高效的Gromov-Wasserstein损失计算，避免嵌套循环
    """
    device = node_embeddings.device
    N, C = node_embeddings.size(0), prototypes.size(0)
    
    # 1. 计算节点间距离矩阵（批量计算）
    node_norm = F.normalize(node_embeddings, dim=1)  # [N, d]
    node_dist = 1 - torch.matmul(node_norm, node_norm.T)  # [N, N] 余弦距离
    
    # 2. 计算原型间距离矩阵
    proto_norm = F.normalize(prototypes, dim=1)  # [C, d]
    proto_dist = 1 - torch.matmul(proto_norm, proto_norm.T)  # [C, C]
    
    # 3. 计算传输计划（软分配）
    node_proto_sim = torch.matmul(node_norm, proto_norm.T)  # [N, C]
    transport_plan = F.softmax(node_proto_sim / 0.1, dim=1)  # [N, C]
    
    # 4. 高效的GW损失计算（矩阵化）
    # 原理：||D_nodes - P @ D_proto @ P^T||_F^2
    # 其中P是传输计划矩阵
    
    # 计算 P @ D_proto @ P^T （期望的原型距离）
    proto_expected = torch.matmul(transport_plan, torch.matmul(proto_dist, transport_plan.T))  # [N, N]
    
    # GW损失：Frobenius范数的平方
    gw_loss = torch.norm(node_dist - proto_expected, p='fro') ** 2 / (N * N)
    
    # 5. 熵正则化
    entropy_reg = -torch.sum(transport_plan * torch.log(transport_plan + 1e-8)) / N
    
    return gw_loss + reg * entropy_reg

def compute_prototype_diversity_loss_efficient(prototypes, margin=0.1, min_margin=0.05):
    """
    改进的原型多样性损失，动态调整margin
    """
    proto_norm = F.normalize(prototypes, dim=1)  # [C, d]
    similarity_matrix = torch.matmul(proto_norm, proto_norm.T)  # [C, C]
    
    # 创建掩码，排除对角线
    mask = ~torch.eye(prototypes.size(0), dtype=torch.bool, device=prototypes.device)
    
    # 动态margin：如果相似度都很低，降低margin
    avg_sim = similarity_matrix[mask].mean()
    dynamic_margin = max(min_margin, min(margin, avg_sim.item() + 0.1))
    
    # 计算多样性损失
    diversity_loss = F.relu(similarity_matrix[mask] - dynamic_margin).mean()
    
    return diversity_loss
# 在训练循环中动态调整温度
def adjust_temperature(epoch, initial_temp=0.1):
    """动态调整原型层温度"""
    if epoch <= 100:
        return initial_temp
    elif epoch <= 250:
        return initial_temp * 0.8  # 降低温度，让分配更确定
    else:
        return initial_temp * 0.6

def update_prototypes_ema_efficient(prototypes, node_embeddings, assignments, momentum=0.9):
    """
    高效的EMA原型更新，批量计算
    """
    with torch.no_grad():
        # 计算加权中心：assignments^T @ node_embeddings / sum(assignments, dim=0)
        weighted_sum = torch.matmul(assignments.T, node_embeddings)  # [C, d]
        weights_sum = assignments.sum(dim=0, keepdim=True).T  # [C, 1]
        
        # 避免除零
        weights_sum = torch.clamp(weights_sum, min=1e-8)
        new_centers = weighted_sum / weights_sum  # [C, d]
        
        # EMA更新
        prototypes.data = momentum * prototypes.data + (1 - momentum) * new_centers

def compute_structure_consistency_loss(node_embeddings, assignments, adj_matrix):
    """
    结构一致性损失：相邻节点应该有相似的原型分配
    完全矩阵化实现
    """
    # 获取邻接矩阵的边
    edge_indices = adj_matrix.nonzero(as_tuple=True)
    if len(edge_indices[0]) == 0:
        return torch.tensor(0.0, device=node_embeddings.device)
    
    # 批量计算相邻节点的分配差异
    src_assignments = assignments[edge_indices[0]]  # [E, C]
    dst_assignments = assignments[edge_indices[1]]  # [E, C]
    
    # 计算KL散度或MSE损失
    consistency_loss = F.mse_loss(src_assignments, dst_assignments)
    
    return consistency_loss

def compute_assignment_entropy_loss(assignments, target_entropy='high'):
    """
    分配熵损失：控制分配的确定性
    target_entropy: 'high' 鼓励多样性, 'low' 鼓励确定性
    """
    # 计算每个节点分配的熵
    entropy = -torch.sum(assignments * torch.log(assignments + 1e-8), dim=1)  # [N]
    
    if target_entropy == 'low':
        # 鼓励确定性分配（低熵）
        return entropy.mean()
    else:
        # 鼓励多样性分配（高熵）
        return -entropy.mean()
def compute_static_prototypes_by_kmeans(embeddings, n_clusters):
    """
    使用KMeans计算静态原型（聚类中心）
    embeddings: [N, d] 节点嵌入
    n_clusters: 聚类数量
    返回: prototypes [C, d], cluster_labels [N]
    """
    # 转换为numpy进行KMeans
    embeddings_np = embeddings.detach().cpu().numpy()
    
    # KMeans聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings_np)
    
    # 聚类中心作为原型
    prototypes = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
    cluster_labels = torch.tensor(cluster_labels, dtype=torch.long)
    
    return prototypes, cluster_labels

def dynamic_hard_negative_mining(embeddings, mask_neg_inter, top_k=0.3):
    """动态挖掘难负样本"""
    if mask_neg_inter is None:
        return mask_neg_inter
    
    # 计算嵌入相似度
    similarities = torch.matmul(embeddings, embeddings.T)
    
    # 获取负样本对的相似度
    row = mask_neg_inter.storage.row()
    col = mask_neg_inter.storage.col()
    neg_similarities = similarities[row, col]
    
    # 选择相似度最高的难负样本（最容易混淆的）
    num_hard = int(len(neg_similarities) * top_k)
    if num_hard > 0:
        _, hard_indices = torch.topk(neg_similarities, num_hard)
        hard_indices = hard_indices.cpu()  # 保证在CPU上
        
        # 构建新的难负样本mask
        hard_rows = row[hard_indices]
        hard_cols = col[hard_indices]
        hard_values = torch.ones(len(hard_indices))
        
        return SparseTensor(
            row=hard_rows, col=hard_cols, value=hard_values, 
            sparse_sizes=mask_neg_inter.sizes()
        )
    
    return mask_neg_inter

def compute_embedding_compactness_loss(embeddings, assignments):
    """计算嵌入紧致性损失，防止嵌入过于分散"""
    # 计算每个簇内的紧致性
    cluster_centers = torch.matmul(assignments.T, embeddings) / (assignments.sum(dim=0, keepdim=True).T + 1e-8)
    
    # 计算节点到其分配簇中心的距离
    assigned_centers = torch.matmul(assignments, cluster_centers)
    compactness_loss = F.mse_loss(embeddings, assigned_centers)
    
    # 全局紧致性：控制整体嵌入的方差
    global_center = embeddings.mean(dim=0, keepdim=True)
    global_variance = ((embeddings - global_center) ** 2).mean()
    
    # 结合局部和全局紧致性
    total_compactness = compactness_loss + 0.1 * global_variance
    
    return total_compactness
def compute_prototype_loss_alternative(embeddings, assignments, prototypes):
    """
    替代的原型损失计算方法
    """
    # 方法1: 直接计算每个节点到其分配原型的距离
    # assignments: [N, C], prototypes: [C, D]
    
    # 获取每个节点的最近原型索引
    closest_proto_idx = assignments.argmax(dim=1)  # [N]
    closest_prototypes = prototypes[closest_proto_idx]  # [N, D]
    
    # 计算距离损失
    distance_loss = F.mse_loss(embeddings, closest_prototypes)
    
    # 方法2: 加权距离损失
    weighted_prototypes = torch.matmul(assignments, prototypes)  # [N, D]
    weighted_loss = F.mse_loss(embeddings, weighted_prototypes)
    
    # 结合两种方法
    total_loss = 0.7 * weighted_loss + 0.3 * distance_loss
    
    return total_loss, weighted_loss, distance_loss

def train():
    """
    训练主流程：数据加载、采样、模型构建、训练、评估。
    """
    randint = random.randint(1, 1000000)  # 随机生成一个种子
    setup_seed(560477)  # 设置所有相关库的随机种子，保证实验可复现
    if args.verbose:
        print('random seed : ', 560477, '\n', args)  # 打印当前随机种子和参数
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 自动选择GPU或CPU
    path = 'data/'  # 数据集路径
    # 根据参数选择数据集
    if args.dataset in ['Cora', 'Citeseer']:
        dataset = Planetoid(path, args.dataset)  # 加载Planetoid类数据集
    elif args.dataset in ['Photo', 'Computers']:
        dataset = Amazon(path, args.dataset)  # 加载Amazon类数据集
    else:
        raise RuntimeError(f"Unknown dataset {args.dataset}")  # 未知数据集报错

    data = dataset[0]  # 获取图数据对象
    x, edge_index,y = data.x, data.edge_index, data.y  # 节点特征、边索引、标签
    ev = EnhanceView(
        num_feature=x.shape[1],   # 节点特征维度
        gen_hid=512,              # 隐藏层维度（你可以根据需要调整）
        com_xi_v1=0.1,            # 原始图增强权重
        com_xi_v2=0.7,            # 特征图增强权重
        dropout=0.2,     # dropout
        pyg=False,                # 是否用pyg实现
        big=False                 # 是否用大模型分支
    )

    N, E = data.num_nodes, data.num_edges  # 节点数、边数
    edge_index = to_undirected(add_remaining_self_loops(edge_index)[0])  # 转为无向图并加自环

    adj1 = SparseTensor(row=edge_index[0], col=edge_index[1], sparse_sizes=(N, N))  # 构造稀疏邻接矩阵
    adj1.fill_value_(1.)  # 所有边权重设为1
    new_v1 = ev(
        adj1,          # 原始邻接矩阵
        x,              # 节点特征
        edge_index,     # 边索引
        N               # 节点数
    )
    # -----------------------加载特征视图---------------------
    knn_adj_path = f'dataset/{args.dataset}/knn/v2/v2_knn.npz'
    adj_knn = sp.load_npz(knn_adj_path).toarray()  # 加载为稠密邻接矩阵
    # 转为 torch_sparse.SparseTensor
    row, col = np.nonzero(adj_knn)  # numpy 版本的 nonzero
    value = adj_knn[row, col]
    row = torch.LongTensor(row)
    col = torch.LongTensor(col)
    value = torch.tensor(value, dtype=torch.float32)
    adj_knn_sparse = SparseTensor(row=row, col=col, value=value, sparse_sizes=adj_knn.shape)
    edge_index_knn = torch.stack([adj_knn_sparse.storage.row(), adj_knn_sparse.storage.col()], dim=0)
    new_v2 = ev(
        adj_knn_sparse,          # 原始邻接矩阵
        x,              # 节点特征
        edge_index_knn,     # 边索引
        N               # 节点数
    )
    diff_adj_path = f'dataset/{args.dataset}/diff/v2/v2_diff.npz'
    adj_diff = sp.load_npz(diff_adj_path).toarray()  # 加载为稠密邻接矩阵
    # 转为 torch_sparse.SparseTensor
    row, col = np.nonzero(adj_diff)  # numpy 版本的 nonzero
    value = adj_diff[row, col]
    row = torch.LongTensor(row)
    col = torch.LongTensor(col)
    value = torch.tensor(value, dtype=torch.float32)
    adj_diff_sparse = SparseTensor(row=row, col=col, value=value, sparse_sizes=adj_diff.shape)
    edge_index_diff = torch.stack([adj_diff_sparse.storage.row(), adj_diff_sparse.storage.col()], dim=0)
    from magi.contrastive_pair_builder import generate_pos_pairs  # entropy new_v1.detach()new_v1.detach()
    mask_strong_pos1, mask_pos1, mask_neg1, mask_strong_neg1 = generate_pos_pairs(adj1, tree_high=7, pooling_type='entropy',view='v1')  # 根据采样子图生成正负样本掩码
    mask_strong_pos2, mask_pos2, mask_neg2, mask_strong_neg2 = generate_pos_pairs(adj_diff_sparse, tree_high=7, pooling_type='entropy',view='v2')  # 根据采样子图生成正负样本掩码

    # 创建交集的强正样本掩码
    mask_strong_pos_inter = mask_intersection(mask_strong_pos1,mask_strong_pos2)
    # 正样本交集
    mask_pos_inter = mask_intersection(mask_pos1, mask_pos2)
    # 负样本交集
    mask_neg_inter = mask_intersection(mask_neg1, mask_neg2) # 确保mask_neg2与mask_pos_inter在同一设备上
    # 强负样本的交集
    mask_strong_neg_inter = mask_intersection(mask_strong_neg1, mask_strong_neg2)
    # filter_strong_neg = filter_strong_neg_by_jaccard(mask_strong_neg_inter, adj1, theta=0.0013, hop=2)  # 用Jaccard相似度筛除强负样本对
    print('---------------选用样本对-----------------')
    calc_pair_accuracy(mask_strong_pos_inter, y, "强正")
    calc_pair_accuracy(mask_pos_inter, y, "正")
    # calc_pair_accuracy(mask_neg_inter, y, "负")
    calc_pair_accuracy(mask_strong_neg_inter, y, "强负")
    # print('--------------------------------')
    #---------------------------------------------------------
    hidden = list(map(int, args.hidden.split(',')))  # 解析隐藏层维度
    if args.projection == '':
        projection = None  # 不使用投影头
    else:
        projection = list(map(int, args.projection.split(',')))  # 解析投影头维度

    encoder = Encoder(data.num_features, hidden, base_model=GCNConv, dropout=args.dropout, ns=args.ns).to(device)  # 构造编码器
    model = Model(encoder, in_channels=hidden[-1], project_hidden=projection, tau=args.tau).to(device)  # 构造整体模型
    x, edge_index = data.x.to(device), data.edge_index.to(device)  # 数据转到设备


    dataset2n_clusters = {'Cora': 7, 'Citeseer': 6, 'Photo': 8, 'Computers': 10}  # 聚类类别数
    n_clusters = dataset2n_clusters[args.dataset]  # 当前数据集类别数
    contrastive_loss_fn = MultiContrastiveLoss(temperature=0.2, w_strong_pos=4.0, w_pos=1.5, w_neg=0, w_strong_neg=0.8)  # 定义对比损失函数
    #-------------------------------原型----------------------------------
     # 替换原型相关代码
    num_prototypes = int(dataset2n_clusters[args.dataset])
    prototype_layer = PrototypeLayer(num_prototypes, hidden[-1], temperature=0.5).to(device)  # 提高初始温度
    
    # 延迟初始化原型，先让对比学习稳定
    prototype_initialized = False
    
    # 优化器
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(prototype_layer.parameters()), 
        lr=args.lr, weight_decay=args.wd
    )
    
    # 预计算邻接矩阵（稠密格式，用于结构一致性）
    adj_dense = SparseTensor.from_edge_index(edge_index, sparse_sizes=(N, N)).to_dense().to(device)
    
    # 在训练循环中替换相关部分
    for epoch in trange(1, args.epochs + 1, desc="Training"):
        model.train()
        prototype_layer.train()
        optimizer.zero_grad()
        
        # 1. 获取节点嵌入
        out = model(x, edge_index)
        out = scale(out)
        out = F.normalize(out, p=2, dim=1)
        
        # 2. 增强的对比学习损失
        loss_contrastive = contrastive_loss_fn(
            out, mask_strong_pos_inter, mask_pos_inter, mask_neg_inter, mask_strong_neg_inter,
        )
        loss_contrastive = loss_contrastive/100
        
        # 初始化原型相关损失为0
        loss_prototype = torch.tensor(0.0, device=device)
        loss_diversity = torch.tensor(0.0, device=device)
        loss_structure = torch.tensor(0.0, device=device)
        loss_compactness = torch.tensor(0.0, device=device)  # 初始化紧致性损失
        
        # 初始化assignments为None，避免UnboundLocalError
        assignments = None
        
        # 3. 多阶段训练策略
        if epoch >= 50:
            if not prototype_initialized:
                # 改进的原型初始化
                prototypes_init, _ = improved_prototype_initialization(out.detach(), num_prototypes)
                prototype_layer.prototypes.data = prototypes_init.to(device)
                prototype_initialized = True
                print(f"Epoch {epoch}: 改进原型初始化完成")
            
            assignments, similarities = prototype_layer(out, mode='soft')
            
            # 获取多阶段训练权重
            proto_weight, div_weight, struct_weight, entropy_weight = multi_stage_training_strategy(
                epoch, model, prototype_layer, out, adj_dense, assignments
            )
            
            # 原型损失
            proto_centers = torch.matmul(assignments, prototype_layer.prototypes)
            loss_prototype = F.mse_loss(out, proto_centers) * proto_weight
            
            # 多样性损失
            loss_diversity = compute_prototype_diversity_loss_efficient(
                prototype_layer.prototypes, margin=0.15
            ) * div_weight
            
            # 结构一致性损失
            loss_structure = compute_structure_consistency_loss(
                out, assignments, adj_dense
            ) * struct_weight
            
            # 紧致性损失（只在原型初始化后计算）
            loss_compactness = compute_embedding_compactness_loss(out, assignments)
            
            # 自适应原型更新
            if epoch % 5 == 0:
                adaptive_prototype_update(
                    prototype_layer.prototypes, out.detach(), assignments.detach(), 
                    epoch, momentum=0.85
                )
        
        # 组合损失
        loss = loss_contrastive + loss_prototype + loss_diversity + loss_structure + loss_compactness
        
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        torch.nn.utils.clip_grad_norm_(prototype_layer.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # 改进的日志输出
        if epoch % 25 == 0:
            with torch.no_grad():
                if prototype_initialized and assignments is not None:
                    max_probs = assignments.max(dim=1)[0]
                    confidence = max_probs.mean()
                    proto_sim = F.cosine_similarity(
                        prototype_layer.prototypes.unsqueeze(1),
                        prototype_layer.prototypes.unsqueeze(0), dim=2
                    )
                    proto_sim.fill_diagonal_(0)
                    avg_proto_sim = proto_sim.abs().mean()
                    
                    print(f"Epoch {epoch}: contrast={loss_contrastive.item():.4f}, "
                        f"prototype={loss_prototype.item():.4f}, confidence={confidence.item():.4f}, "
                        f"proto_sim={avg_proto_sim.item():.4f}")
                else:
                    # epoch < 50时，只有对比学习损失
                    print(f"Epoch {epoch}: contrast={loss_contrastive.item():.4f} (warmup)")
    
    
    
    
    # --------- 评估 ---------
    with torch.no_grad():
        model.eval()  # 设置模型为评估模式
        out = model(x, edge_index)  # 再次前向传播，得到最终嵌入
        out = scale(out)  # 归一化
        out = F.normalize(out, p=2, dim=1).detach().cpu()  # L2归一化并转为CPU
        acc, nmi, ari, f1_macro, f1_micro = clustering(out.numpy(), n_clusters, y.numpy(), spectral_clustering=True)  # 聚类评估
    print(f'train over | ACC={acc:.4f}, NMI={nmi:.4f},  ARI={ari:.4f}, f1_macro={f1_macro:.4f}, f1_micro={f1_micro:.4f}')  # 打印评估结果
    # --------- t-SNE 可视化并保存 ---------
    tsne = TSNE(n_components=2, random_state=42)
    out_2d = tsne.fit_transform(out.numpy())
    plt.figure(figsize=(7, 7))
    scatter = plt.scatter(out_2d[:, 0], out_2d[:, 1], c=y.cpu().numpy(), cmap='tab10', s=10, alpha=0.7)
    plt.title('t-SNE Visualization of Node Embeddings')
    plt.xlabel('TSNE-1')
    plt.ylabel('TSNE-2')
    plt.colorbar(scatter, ticks=range(len(np.unique(y.cpu().numpy()))))
    plt.tight_layout()

    # 创建可视化文件夹
    vis_dir = 'visualization'
    os.makedirs(vis_dir, exist_ok=True)
    # 生成带时间的文件名
    now = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    img_path = os.path.join(vis_dir, f'tsne_{args.dataset}_{now}.png')
    plt.savefig(img_path, dpi=300)
    plt.close()
    print(f"t-SNE 可视化已保存到: {img_path}")
        
   

    return acc, nmi, ari, f1_macro, f1_micro  # 返回评估指标

def run(runs=1, result=None):
    """
    多次重复实验，统计均值和方差，可保存结果到csv。
    """
    if result:
        with open(result, 'w', encoding='utf-8-sig', newline='') as f_w:  # 如果指定了结果文件，先写表头
            writer = csv.writer(f_w)
            writer.writerow(['runs', 'acc', 'nmi', 'ari', 'f1_macro', 'f1_micro'])

    ACC, NMI, ARI, F1_MA, F1_MI = [], [], [], [], []  # 初始化各项指标的列表
    for i in range(runs):
        print(f'\n----------------------runs {i+1: d} start')  # 打印当前实验轮次
        acc, nmi, ari, f1_macro, f1_micro = train()  # 调用train函数，返回本轮结果
        print(f'\n----------------------runs {i+1: d} over')  # 打印本轮结束

        if result:
            with open(result, 'a', encoding='utf-8', newline='') as f_w:  # 如果指定了结果文件，追加写入本轮结果
                writer = csv.writer(f_w)
                writer.writerow([i+1, acc, nmi, ari, f1_macro, f1_micro])
        ACC.append(acc)      # 保存本轮ACC
        NMI.append(nmi)      # 保存本轮NMI
        ARI.append(ari)      # 保存本轮ARI
        F1_MA.append(f1_macro)  # 保存本轮f1_macro
        F1_MI.append(f1_micro)  # 保存本轮f1_micro
    ACC = np.array(ACC)  # 转为numpy数组，方便后续统计
    NMI = np.array(NMI)
    ARI = np.array(ARI)
    F1_MA = np.array(F1_MA)
    F1_MI = np.array(F1_MI)

    print(f'mean | ACC={ACC.mean():.4f}, NMI={NMI.mean():.4f},  ARI={ARI.mean():.4f}, '
          f'f1_macro={F1_MA.mean():.4f}, f1_micro={F1_MI.mean():.4f}')  # 打印各项指标均值
    print(f'std | ACC={ACC.std():.4f}, NMI={NMI.std():.4f},  ARI={ARI.std():.4f}, '
          f'f1_macro={F1_MA.std():.4f}, f1_micro={F1_MI.std():.4f}')  # 打印各项指标标准差

    if result:
        with open(result, 'a', encoding='utf-8-sig', newline='') as f_w:  # 如果指定了结果文件，追加写入均值和方差
            writer = csv.writer(f_w)
            writer.writerow(['mean', ACC.mean(), NMI.mean(), ARI.mean(), F1_MA.mean(), F1_MI.mean()])
            writer.writerow(['std', ACC.std(), NMI.std(), ARI.std(), F1_MA.std(), F1_MI.std()])


if __name__ == '__main__':
    result = None
    run(args.runs, result)
    # tau_grid = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]  # 你想要搜索的tau取值
    # for tau in tau_grid:
    #     print(f"\n==== Grid Search: tau={tau} ====")
    #     args.tau = tau
    #     run(args.runs, result)
