from itertools import combinations
import os
import pickle
import random

import scipy.sparse as sp
import torch
from util.build_codingTree import build_k_coding_tree 

import numpy as np
def get_partition_indices(partitions,tree_height):
    partitions_indices = []
    temp = None
    for k in range(0, tree_height - 1):
        if k == 0:
            temp = partitions[k].cuda()
        else:
            temp = torch.sparse.mm(temp, partitions[k].cuda())
        partitions_indices.append(((temp._indices()[1]).view(-1, 1)).to_dense())
    return partitions_indices
def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def generate_pos_pairs(adj, tree_high=6, pooling_type='entropy', view='v1'):
    ori_view = adj.to_dense().cpu().numpy()
    partitions_path = f'debug_partitions_{tree_high}_{pooling_type}_{view}.pkl'
    if os.path.exists(partitions_path):
        with open(partitions_path, 'rb') as f:
            saved = pickle.load(f)
            partitions = saved['partitions']
            node2community = saved['node2community']
    else:
        tree, partitions, node2community = build_k_coding_tree(ori_view, tree_high, pooling_type)
        with open(partitions_path, 'wb') as f:
            pickle.dump({
                'partitions': partitions,
                'node2community': node2community
            }, f)
    # ------------------------------------------------
    partition1_indices = get_partition_indices(partitions, tree_high)
    num_layers = len(node2community)
    num_nodes = node2community[0].shape[0]
    comm_ids = np.stack([np.argmax(p, axis=1) for p in node2community], axis=0)

    idx_i, idx_j = np.triu_indices(num_nodes, k=1)

    # 强正样本：全部层都一样
    sim_matrix_strong = (comm_ids[:, :, None] == comm_ids[:, None, :]).sum(axis=0) / num_layers
    sim_vals_strong = sim_matrix_strong[idx_i, idx_j]
    strong_pos_mask = sim_vals_strong == 1.0

    # 正样本：除了最高层（根节点层），其余层都一样
    # if num_layers > 1:
    #     sim_matrix_pos = (comm_ids[:-2, :, None] == comm_ids[:-2, None, :]).sum(axis=0) / (num_layers - 2)
    #     sim_vals_pos = sim_matrix_pos[idx_i, idx_j]
    #     pos_mask = sim_vals_pos == 1.0
    # else:
    #     sim_vals_pos = sim_vals_strong
    #     pos_mask = strong_pos_mask
    
    sim_matrix_pos = (comm_ids[:, :, None] == comm_ids[:, None, :]).sum(axis=0) / num_layers
    sim_vals_pos = sim_matrix_pos[idx_i, idx_j]
    pos_mask = (sim_vals_pos >= 0.8) & (sim_vals_pos < 1.0)


    # 负样本和强负样本逻辑不变
    sim_matrix = (comm_ids[:, :, None] == comm_ids[:, None, :]).sum(axis=0) / num_layers
    sim_vals = sim_matrix[idx_i, idx_j]
    neg_mask = (sim_vals > 0.0) & (sim_vals <= 0.5)
    strong_neg_mask = sim_vals == 0.0

    from torch_sparse import SparseTensor
    def build_mask(mask, vals):
        return SparseTensor(
            row=torch.LongTensor(idx_i[mask]),
            col=torch.LongTensor(idx_j[mask]),
            value=torch.FloatTensor(vals[mask]),
            sparse_sizes=(num_nodes, num_nodes)
        )
    mask_strong_pos = build_mask(strong_pos_mask, sim_vals_strong)
    mask_pos = build_mask(pos_mask, sim_vals_pos)
    mask_neg = build_mask(neg_mask, sim_vals)
    mask_strong_neg = build_mask(strong_neg_mask, sim_vals)

    # 打印调试信息
    # print("node2community 层数:", len(node2community))
    # print(f"强正样本对数量: {mask_strong_pos.nnz()}")
    # print(f"正样本对数量: {mask_pos.nnz()}")
    # print(f"负样本对数量: {mask_neg.nnz()}")
    # print(f"强负样本对数量: {mask_strong_neg.nnz()}")
        # 输出每一层的社区分布情况
    # for i, p in enumerate(node2community):
    #     comm_id = np.argmax(p, axis=1)
    #     unique, counts = np.unique(comm_id, return_counts=True)
    #     print(f"第{i}层 社区数: {len(unique)}，分布: {dict(zip(unique, counts))}")
    #-----------------保存所有相似情况------------------
    # 计算所有节点对的社区一致比例（不做类别区分）
    # sim_matrix_all = (comm_ids[:, :, None] == comm_ids[:, None, :]).sum(axis=0) / num_layers
    # # 只保留上三角（不含对角线）的相似度
    # sim_vals_all = sim_matrix_all[idx_i, idx_j]
    # # 保存为npy文件
    # np.save(f"sim_vals_all_{view}.npy", sim_vals_all)
    return mask_strong_pos, mask_pos, mask_neg, mask_strong_neg

if __name__ == '__main__':
    num_nodes = 1000
    # 生成对称邻接矩阵，稀疏度可调
    adj = np.random.rand(num_nodes, num_nodes)
    adj = (adj + adj.T) / 2
    adj[adj < 0.98] = 0  # 控制稀疏度
    adj[adj >= 0.98] = 1
    np.fill_diagonal(adj, 0)  # 去除自环
    # 设置编码树参数
    tree_high = 6  # 层数可调
    pooling_type = 'entropy'  # 可选 'entropy', 'sum', 'mean'

    # 构建编码树

    # for i, p in enumerate(partitions):
    #     print(f"第{i}层 shape: {p.to_dense().shape}")
    #     print(f"第{i}层节点数: {p.to_dense().shape[0]}")
    mask_strong, mask_pos = generate_pos_pairs(adj, tree_high, pooling_type)
    print(f"强正样本对数量: {mask_strong.nnz()}")
    print(f"正样本对数量: {mask_pos.nnz()}")
