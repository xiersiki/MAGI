import numpy as np
import random
import scipy.io as scio
import scipy.sparse as sp
from sklearn.neighbors import kneighbors_graph
from torch_geometric.utils import add_remaining_self_loops, remove_self_loops
import torch
import torch_sparse


def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

def get_final_graph(fusion_v, sim, com_xi):
    n = fusion_v.size(0)
    e1_array = [0] * n
    better_k = 0
    for i in range(1, 30):
        e1_array[i] = calc_e1(sprase_graph(fusion_v, com_xi, sim, i))
        if e1_array[i-1] < e1_array[i-2] and e1_array[i-1] < e1_array[i]:
            better_k = i -1
            break
    if better_k == 0:
        better_k = 20
    result_matrix = sprase_graph(fusion_v, com_xi, sim, better_k)
    return result_matrix, better_k

def sprase_graph(fusion_v, com_xi, sim, k):
    """Get the indices of the largest k values for each row."""
    top_k_values, top_k_indices = torch.topk(sim, k, dim=1)
    knn_graph = torch.zeros_like(sim)
    knn_graph.scatter_(1, top_k_indices, top_k_values)
    knn_graph = knn_graph / knn_graph.sum(dim=1, keepdim=True)
    result_matrix = com_xi * knn_graph.cuda() + fusion_v.cuda()
    return result_matrix

def sparse_mx_to_torch_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape).to_dense().cuda()

def calc_e1(adj: torch.Tensor):
    """Caculate entropy"""
    adj = adj - torch.diag_embed(torch.diag(adj))
    degree = adj.sum(dim=1)
    vol = adj.sum()
    idx = degree.nonzero().reshape(-1)
    g = degree[idx]
    e1 =  -((g / vol) * torch.log2(g / vol)).sum()
    return e1.item()




