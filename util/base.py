from networkx import to_undirected
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_sparse import SparseTensor

from util.build_codingTree import build_k_coding_tree


class GCN_two_pyg(nn.Module):
    def __init__(self, input_dim, hid_dim1, hid_dim2, dropout=0., activation="relu"):
        super(GCN_two_pyg, self).__init__()
        self.conv1 = GCNConv(input_dim, hid_dim1)
        self.conv2 = GCNConv(hid_dim1, hid_dim2)

        self.dropout = dropout
        assert activation in ["relu", "leaky_relu", "elu"]
        self.activation = getattr(F, activation)

    def forward(self, feature, adj):
        adj = SparseTensor.from_dense(adj.to_dense())
        x1 = self.activation(self.conv1(feature, adj))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.conv2(x1, adj)
        return x2

class GCN_one_pyg(nn.Module):
    def __init__(self, in_ft, out_ft, bias=True, activation=None):
        super(GCN_one_pyg, self).__init__()
        self.conv1 = GCNConv(in_ft, out_ft)
        self.activation = activation
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)

    def forward(self, feat, adj):
        adj = SparseTensor.from_dense(adj.to_dense())
        out = self.conv1(feat, adj)
        if self.bias is not None:
            out += self.bias
        if self.activation is not None:
            out = self.activation(out)
        return out

class GCN_two(nn.Module):
    def __init__(self, input_dim, hid_dim1, hid_dim2, dropout=0., activation="relu"):
        super(GCN_two, self).__init__()
        self.conv1 = GCN_one(input_dim, hid_dim1)
        self.conv2 = GCN_one(hid_dim1, hid_dim2)

        self.dropout = dropout
        assert activation in ["relu", "leaky_relu", "elu"]
        self.activation = getattr(F, activation)

    def forward(self, feature, adj):
        x1 = self.activation(self.conv1(feature, adj))
        x1 = F.dropout(x1, p=self.dropout, training=self.training)
        x2 = self.conv2(x1, adj)
        return x2


class GCN_one(nn.Module):
    def __init__(self, in_ft, out_ft, bias=True, activation=None):
        super(GCN_one, self).__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.activation = activation
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_ft))
            self.bias.data.fill_(0.0)
        else:
            self.register_parameter('bias', None)

        for m in self.modules():
            self.weights_init(m)

    def weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight.data)
            if m.bias is not None:
                m.bias.data.fill_(0.0)

    def forward(self, feat, adj):
        adj = adj.to_dense()
        feat = self.fc(feat)
        out = torch.spmm(adj, feat)
        if self.bias is not None:
            out += self.bias
        if self.activation is not None:
            out = self.activation(out)
        return out


class MLP(nn.Module):
    def __init__(self, num_layers, input_dim, hidden_dim, activation):

        super(MLP, self).__init__()

        self.linear_or_not = True  # default is linear model
        self.num_layers = num_layers
        self.activation = activation

        if num_layers < 1:
            raise ValueError("number of layers should be positive!")
        elif num_layers == 1:
            # Linear model
            self.linear = nn.Linear(input_dim, hidden_dim)
        else:
            # Multi-layer model
            self.linear_or_not = False
            self.linears = torch.nn.ModuleList()
            self.batch_norms = torch.nn.ModuleList()

            self.linears.append(nn.Linear(input_dim, hidden_dim))
            for layer in range(num_layers - 2):
                self.linears.append(nn.Linear(hidden_dim, hidden_dim))
            self.linears.append(nn.Linear(hidden_dim, hidden_dim))

            for layer in range(num_layers - 1):
                self.batch_norms.append(nn.BatchNorm1d((hidden_dim)))

    def forward(self, x):
        if self.linear_or_not:
            # If linear model
            return self.linear(x)
        else:
            # If MLP
            h = x
            for layer in range(self.num_layers - 1):
                h = self.activation(self.batch_norms[layer](self.linears[layer](h)))
            return self.linears[self.num_layers - 1](h)

class TCN(nn.Module):
    def __init__(self, tree_height, mlp_layers, input_dim, hidden_dim, pooling_type='entropy', is_concat=False, activation='relu'):
        super(TCN, self).__init__()
        self.tree_height = tree_height
        self.mlp_layers = mlp_layers
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.pooling_type = pooling_type
        self.is_concat = is_concat

        assert activation in ["relu", "leaky_relu", "sigmoid"]
        self.activation = getattr(F, activation)

        ###List of MLPs
        self.mlps = torch.nn.ModuleList([None])
        for layer in range(0, self.tree_height-1):
            if layer == 0:
                self.mlps.append(MLP(mlp_layers, input_dim, hidden_dim, self.activation))
            else:
                self.mlps.append(MLP(mlp_layers, hidden_dim, hidden_dim, self.activation))

    def forward(self, feat, partitions):
        layer_out = []
        for i in range(0, self.tree_height-1):
            feat = self.mlps[i+1](feat)
            feat = torch.spmm(partitions[i].cuda().transpose(0, 1).to(torch.float32), feat)
            layer_out.append(feat)
        return layer_out
    
if __name__ == "__main__":
    import torch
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
    from magi.utils import setup_seed, get_sim, get_mask, scale, clustering
    from magi.model import Model, Encoder
    from util.enhance_view import EnhanceView
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    randint = random.randint(1, 1000000)  # 随机生成一个种子
    setup_seed(randint)  # 设置所有相关库的随机种子，保证实验可复现# 打印当前随机种子和参数
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')  # 自动选择GPU或CPU
    path = '../data/'  # 数据集路径
    # 根据参数选择数据集
    dataset = Planetoid(path, 'Cora')  # 加载Planetoid类数据集
    data = dataset[0]  # 获取图数据对象
    x, edge_index,y = data.x, data.edge_index, data.y  # 节点特征、边索引、标签
    N, E = data.num_nodes, data.num_edges  # 节点数、边数
    edge_index = to_undirected(add_remaining_self_loops(edge_index)[0])  # 转为无向图并加自环

    adj1 = SparseTensor(row=edge_index[0], col=edge_index[1], sparse_sizes=(N, N))  # 构造稀疏邻接矩阵
    adj1.fill_value_(1.)  # 所有边权重设为1
    # 构造分区（one-hot稀疏矩阵）
    ori_view = adj1.to_dense().cpu().numpy()
    tree, partitions, node2community = build_k_coding_tree(ori_view, 7, 'entropy')
    feat = x.to(device) 
    # 实例化模型
    # 参数
    input_dim = x.shape[1]  # Cora特征维度1433
    hidden_dim = 128        # 你可以自定义
    tree_height = 7         # 与编码树一致
    mlp_layers = 2
    model = TCN(tree_height=tree_height, mlp_layers=mlp_layers, input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    # 前向传播
    tcn_outs = model(feat, partitions)
    tcn_node_embeds = torch.spmm(partitions[-1].cuda().to(torch.float32), tcn_outs[-1])  # [num_node, hidden_dim]