import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as cos
import scipy.sparse as sp
from scipy.linalg import fractional_matrix_power, inv


def knn(feat, num_node, k, out_dir, view_name):
    adj = np.zeros((num_node, num_node), dtype=np.int64)
    dist = cos(feat)
    col = np.argpartition(dist, -(k + 1), axis=1)[:, -(k + 1):].flatten()
    adj[np.arange(num_node).repeat(k + 1), col] = 1
    adj = sp.coo_matrix(adj)
    sp.save_npz(f"{out_dir}/{view_name}_knn.npz", adj)

def adj_gen(adj, out_dir, view_name):
    adj = sp.coo_matrix(adj)
    sp.save_npz(f"{out_dir}/{view_name}_adj.npz", adj)

def diff(adj, alpha, out_dir, view_name,topk=12):
    d = np.diag(np.sum(adj, 1))
    dinv = fractional_matrix_power(d, -0.5)
    at = np.matmul(np.matmul(dinv, adj), dinv)
    adj = alpha * inv((np.eye(adj.shape[0]) - (1 - alpha) * at))
    for i in range(adj.shape[0]):
        row = adj[i]
        if np.count_nonzero(row) > topk:
            idx = np.argpartition(row, -topk)[-topk:]
            mask = np.zeros_like(row, dtype=bool)
            mask[idx] = True
            row[~mask] = 0
        adj[i] = (row > 0).astype(np.int32)
    adj = sp.coo_matrix(adj)
    sp.save_npz(f"{out_dir}/{view_name}_diff.npz", adj)

def subgraph(adj, deletion_rate, out_dir, view_name):
    coo_matrix = sp.coo_matrix(adj)
    num_deletions = int(deletion_rate * coo_matrix.nnz)
    indices = np.random.choice(coo_matrix.nnz, size=num_deletions, replace=False)
    subgraph_matrix = sp.coo_matrix((coo_matrix.data[indices], (coo_matrix.row[indices], coo_matrix.col[indices])),
                                shape=coo_matrix.shape)
    subgraph_matrix = subgraph_matrix.toarray()
    subgraph_matrix = sp.csr_matrix(subgraph_matrix)
    sp.save_npz(f"{out_dir}/{view_name}_sub.npz", subgraph_matrix)

def mutual_top_p_feat_graph(feat, num_node, p=0.01, out_dir=None, view_name=None, threshold=None):
    """
    生成互为Top-p%邻居且相似度高于阈值的特征视图（矩阵加速版）。
    :param feat: 节点特征 [num_node, feat_dim]
    :param num_node: 节点数
    :param p: Top-p%（如0.05表示前5%）
    :param out_dir: 输出目录
    :param view_name: 视图名
    :param threshold: 相似度阈值，默认均值
    """
    sim = cos(feat)
    np.fill_diagonal(sim, 0)
    if threshold is None:
        threshold = sim.mean()
    topk = max(1, int(num_node * p))
    threshold = np.quantile(sim, 0.99)  # 上四分位数作为阈值，或手动设为 0.6 ~ 0.8
    # 获取每个节点的top-p%邻居索引（降序）
    top_idx = np.argpartition(-sim, range(topk), axis=1)[:, :topk]  # [num_node, topk]

    # 构建互为top-p邻居的掩码
    mutual_mask = np.zeros((num_node, num_node), dtype=bool)
    row_idx = np.repeat(np.arange(num_node), topk)
    col_idx = top_idx.flatten()
    mutual_mask[row_idx, col_idx] = True
    # 互为邻居：A且B
    mutual_mask = mutual_mask & mutual_mask.T

    # 阈值掩码
    sim_mask = sim > threshold

    # 最终掩码
    final_mask = mutual_mask & sim_mask

    adj = np.zeros((num_node, num_node), dtype=np.int32)
    adj[final_mask] = 1

    adj = sp.coo_matrix(adj)
    num_edges = final_mask.sum()
    edge_density = num_edges / (num_node * num_node)
    print(f"[INFO] 保留边数: {num_edges}, 密度: {edge_density:.6f}, 阈值: {threshold:.4f}")

    sp.save_npz(f"{out_dir}/{view_name}_mutual_top_p_feat.npz", adj)

if __name__ == '__main__':
    import argparse
    import os
    from torch_geometric.datasets import Planetoid, Amazon
    import torch

    parser = argparse.ArgumentParser(description='Generate different graph views for a dataset')
    parser.add_argument('--dataset', type=str, default='Cora', choices=['Cora', 'Citeseer', 'Photo', 'Computers'], help='Dataset name')
    parser.add_argument('--view_type', type=str, default='mutual_top', choices=['knn', 'adj', 'diff', 'subgraph','mutual_top'], help='View type to generate')
    parser.add_argument('--view_name', type=str, default='v2', help='View name (e.g., v1, v2)')
    parser.add_argument('--k', type=int, default=7, help='k for knn')
    parser.add_argument('--alpha', type=float, default=0.5, help='alpha for diff')
    parser.add_argument('--deletion_rate', type=float, default=0.95, help='deletion rate for subgraph')
    args = parser.parse_args()

    data_name = args.dataset
    view_type = args.view_type
    view_name = args.view_name
    path = '../data/'

    # 加载数据集
    if args.dataset in ['Cora', 'Citeseer']:
        dataset = Planetoid(path, args.dataset)
    elif args.dataset in ['Photo', 'Computers']:
        dataset = Amazon(path, args.dataset)
    else:
        raise RuntimeError(f"Unknown dataset {args.dataset}")

    data = dataset[0]
    # 获取邻接矩阵和特征
    if hasattr(data, 'adj') and data.adj is not None:
        adj = data.adj.to_dense().numpy()
    else:
        # 动态构建邻接矩阵
        edge_index = data.edge_index.numpy()
        num_node = data.num_nodes
        adj = np.zeros((num_node, num_node), dtype=np.float32)
        adj[edge_index[0], edge_index[1]] = 1
    num_node = adj.shape[0]
    if hasattr(data, 'x') and data.x is not None:
        feat = data.x.numpy()
    else:
        feat = None

    # 保证自环
    if adj[0, 0] == 0:
        adj = adj + np.eye(num_node)
        print("self-loop!")

   # 创建输出目录
    out_dir = os.path.join('dataset', data_name, view_type, view_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    # 生成视图
    if view_type == "knn":
        if feat is None:
            raise ValueError("Feature matrix is required for knn view.")
        k = args.k
        knn(feat, num_node, k, out_dir, view_name)
    elif view_type == "adj":
        adj_gen(adj, out_dir, view_name)
    elif view_type == "diff":
        alpha = args.alpha
        diff(adj, alpha, out_dir, view_name)
    elif view_type == "subgraph":
        deletion_rate = args.deletion_rate
        subgraph(adj, deletion_rate, out_dir, view_name)
    elif view_type == "mutual_top":
        if feat is None:
            raise ValueError("Feature matrix is required for mutual_top_p_feat_graph view.")
        mutual_top_p_feat_graph(feat, num_node, p=0.05, out_dir=out_dir, view_name=view_name)
    else:
        raise RuntimeError(f"Unknown view_type {view_type}")