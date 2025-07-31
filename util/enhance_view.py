import torch
import torch.nn as nn
import torch_sparse
from .base import GCN_one_pyg, GCN_two
from torch_sparse import SparseTensor
import numpy as np
import sys
sys.path.append('../')
from util.graph_utils import get_final_graph
import torch
import networkx as nx
import matplotlib.pyplot as plt

def plot_graph(adj, title="Graph", filename=None):
    # 如果是 torch_sparse.SparseTensor 或 torch.sparse.FloatTensor
    if hasattr(adj, "to_dense"):
        adj = adj.to_dense()
    adj_np = adj.detach().cpu().numpy()
    G = nx.from_numpy_array(adj_np)
    plt.figure(figsize=(8, 8))
    nx.draw_spring(G, node_size=20, alpha=0.7, edge_color='gray')
    plt.title(title)
    if filename is not None:
        plt.savefig(filename, bbox_inches='tight')
    plt.close()


class GenView(nn.Module):
    def __init__(self, num_feature, hid, com_xi, dropout, pyg, big):
        super(GenView, self).__init__()
        if pyg == False:
            self.gen_gcn = GCN_two(num_feature, 2*hid, hid, dropout)
        else:
            self.gen_gcn = GCN_one_pyg(num_feature, hid, activation=nn.ReLU())
        if big == True:
            self.gen_mlp = nn.Linear(2 * hid, 1)
            nn.init.xavier_normal_(self.gen_mlp.weight, gain=1.414)
            self.relu = nn.ReLU()
            self.softmax = nn.Softmax(dim=1)
            self.dropout = nn.Dropout(dropout)

        self.com_xi = com_xi
        self.big = big

    def forward(self, v_ori, feat, v_indices, num_node):
        emb = self.gen_gcn(feat, v_ori)
        if self.big == True:
            f1 = emb[v_indices[0]]
            f2 = emb[v_indices[1]]
            ff = torch.cat([f1, f2], dim=-1)
            temp = self.gen_mlp(self.dropout(ff)).reshape(-1)
            z_matrix = torch.sparse.FloatTensor(v_indices, temp, (num_node, num_node))
            pi = torch.sparse.softmax(z_matrix, dim=1)
            gen_v = v_ori + self.com_xi * pi
        else:
            # emb_norm = torch.nn.functional.normalize(emb, p=2, dim=1)
            # cosine_sim = emb_norm @ emb_norm.T  # 结果范围在 [-1, 1]
            cosine_sim = torch.sigmoid(emb @ emb.T / 0.4)
            gen_v, better_k = get_final_graph(v_ori, cosine_sim, self.com_xi)
        return gen_v.to_sparse()
    
def normalize(adj):
    adj_ = (adj + adj.t())
    normalized_adj = _normalize(adj_ + torch.eye(adj_.shape[0]).to(adj.device).to_sparse())
    return normalized_adj

def _normalize(mx):
    mx = mx.to_dense()
    rowsum = mx.sum(1) + 1e-6  # avoid NaN
    r_inv = rowsum.pow(-1 / 2).flatten()
    r_inv[torch.isinf(r_inv)] = 0.
    r_mat_inv = torch.diag(r_inv)
    mx = r_mat_inv @ mx
    mx = mx @ r_mat_inv
    return mx.to_sparse()

class EnhanceView(nn.Module):
    def __init__(self, num_feature, gen_hid, com_xi_v1 = 0.1, com_xi_v2 = 0.7, dropout =  0.01, pyg=False, big = False):
        # com_xi_v1原始图的增强权重 com_xi_v2另一个视图的增强权重
        # 是传入节点的特征的维度
        super(EnhanceView, self).__init__()
        self.v1_gen = GenView(num_feature, gen_hid, com_xi_v1, dropout, pyg, big)
        self.v2_gen = GenView(num_feature, gen_hid, com_xi_v2, dropout, pyg, big)

    def forward(self,view1,x,v1_indices,num_node):
        if isinstance(view1, torch_sparse.SparseTensor):
            view1 = view1.to_dense()
        new_v1 = normalize(self.v1_gen(view1, x, v1_indices, num_node))
        # new_v2 = data.normalize(self.v2_gen(data.view2, data.x, data.v2_indices, data.num_node))
        
        # 假设 adj_old, adj_new 都是 [N, N] 的稀疏或稠密张量
        # plot_graph(view1, "Original Graph", filename="original_graph.png")
        # plot_graph(new_v1, "Enhanced Graph", filename="enhanced_graph.png")
        return new_v1
