import csv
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

from magi.utils import setup_seed, get_sim, get_mask, scale, clustering
from magi.model import Model, Encoder
from util.enhance_view import EnhanceView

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
# 计算两种视图下所有类别样本对的交集及同类率
def calc_intersection(mask1, mask2, y, name):
    idx1 = set(zip(mask1.storage.row().tolist(), mask1.storage.col().tolist()))
    idx2 = set(zip(mask2.storage.row().tolist(), mask2.storage.col().tolist()))
    inter_idx = idx1 & idx2
    if len(inter_idx) > 0:
        rows, cols = zip(*inter_idx)
        rows = torch.LongTensor(rows)
        cols = torch.LongTensor(cols)
        values = torch.ones(len(rows))
        mask_inter = SparseTensor(row=rows, col=cols, value=values, sparse_sizes=mask1.sizes())
        calc_pair_accuracy(mask_inter, y, f"{name}交集")
    else:
        print(f"{name}交集 样本对数量: 0, 同类率: nan")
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
    knn_adj_path = f'dataset/{args.dataset}/mutual_top/v2/v2_mutual_top_p_feat.npz'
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
    mask_strong_pos1, mask_pos1, mask_neg1, mask_strong_neg1 = generate_pos_pairs(adj_diff_sparse, tree_high=7, pooling_type='entropy',view='v1')  # 根据采样子图生成正负样本掩码
    mask_strong_pos2, mask_pos2, mask_neg2, mask_strong_neg2 = generate_pos_pairs(adj_knn_sparse, tree_high=7, pooling_type='entropy',view='v2')  # 根据采样子图生成正负样本掩码
    print('---------------结构视图-----------------')
    calc_pair_accuracy(mask_strong_pos1, y, "强正")
    calc_pair_accuracy(mask_pos1, y, "正")
    calc_pair_accuracy(mask_neg1, y, "负")
    calc_pair_accuracy(mask_strong_neg1, y, "强负")
    print('---------------特征视图-----------------')
    calc_pair_accuracy(mask_strong_pos2, y, "强正")
    calc_pair_accuracy(mask_pos2, y, "正")
    calc_pair_accuracy(mask_neg2, y, "负")
    calc_pair_accuracy(mask_strong_neg2, y, "强负")
    print('---------------交集-----------------')
    calc_intersection(mask_strong_pos1, mask_strong_pos2, y, "强正")
    calc_intersection(mask_pos1, mask_pos2, y, "正")
    calc_intersection(mask_neg1, mask_neg2, y, "负")
    calc_intersection(mask_strong_neg1, mask_strong_neg2, y, "强负")
    # mask_strong_pos2, mask_pos2, mask_neg2, mask_strong_neg2 = generate_pos_pairs(adj2, tree_high=6, pooling_type='entropy',view='v2')  # 根据特征子图生成正负样本掩码
    # # -----------------------取交集或者并集------------------
    # # 获取(row, col)索引对
    # idx1 = set(zip(mask_strong_pos1.storage.row().tolist(), mask_strong_pos1.storage.col().tolist()))
    # idx2 = set(zip(mask_strong_pos2.storage.row().tolist(), mask_strong_pos2.storage.col().tolist()))
    # # 交集
    # inter_idx = idx1 & idx2
    # # 并集
    # union_idx = idx1 | idx2
    # rows, cols = zip(*union_idx)
    # values = torch.ones(len(rows))  # 或用原值
    # mask_inter = SparseTensor(row=torch.LongTensor(rows), col=torch.LongTensor(cols), value=values, sparse_sizes=mask_strong_pos1.sizes())
    #---------------------------------------------------------
    return
    hidden = list(map(int, args.hidden.split(',')))  # 解析隐藏层维度
    if args.projection == '':
        projection = None  # 不使用投影头
    else:
        projection = list(map(int, args.projection.split(',')))  # 解析投影头维度

    encoder = Encoder(data.num_features, hidden, base_model=GCNConv, dropout=args.dropout, ns=args.ns).to(device)  # 构造编码器
    model = Model(encoder, in_channels=hidden[-1], project_hidden=projection, tau=args.tau).to(device)  # 构造整体模型
    x, edge_index = data.x.to(device), data.edge_index.to(device)  # 数据转到设备
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)  # Adam优化器

    dataset2n_clusters = {'Cora': 7, 'Citeseer': 6, 'Photo': 8, 'Computers': 10}  # 聚类类别数
    n_clusters = dataset2n_clusters[args.dataset]  # 当前数据集类别数

    # --------- 训练循环 ---------
    for epoch in range(1, args.epochs + 1):
        model.train()  # 设置模型为训练模式
        optimizer.zero_grad()  # 梯度清零
        out = model(x, edge_index)  # 前向传播，得到节点嵌入
        out = scale(out)  # 归一化处理
        out = F.normalize(out, p=2, dim=1)  # L2归一化
        loss = model.loss(out, mask_strong_pos1, mask_pos1, mask_neg1, mask_strong_neg1)  # 计算对比损失
        loss.backward()  # 反向传播
        optimizer.step()  # 参数更新
        if args.verbose:
            print(f'(T) | Epoch={epoch:03d}, loss={float(loss):.4f}')  # 打印当前轮损失

    # --------- 评估 ---------
    with torch.no_grad():
        model.eval()  # 设置模型为评估模式
        out = model(x, edge_index)  # 再次前向传播，得到最终嵌入
        out = scale(out)  # 归一化
        out = F.normalize(out, p=2, dim=1).detach().cpu()  # L2归一化并转为CPU
        acc, nmi, ari, f1_macro, f1_micro = clustering(out.numpy(), n_clusters, y.numpy(), spectral_clustering=True)  # 聚类评估

    print(f'train over | ACC={acc:.4f}, NMI={nmi:.4f},  ARI={ari:.4f}, f1_macro={f1_macro:.4f}, f1_micro={f1_micro:.4f}')  # 打印评估结果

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
        train()  # 调用train函数，返回本轮结果

   


if __name__ == '__main__':
    result = None
    run(args.runs, result)
