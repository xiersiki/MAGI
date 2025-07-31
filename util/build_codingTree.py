import math
import numpy as np
import networkx as nx
import torch
from .codingTree_utils import PartitionTreeNode, partitionTreeFromMatrix


def compute_entropy_element(coding_tree,node):
    """Getting variable"""
    gi = node.g
    degree_sum = coding_tree.VOL
    vi = node.vol
    if node.parent:
        vifa_id = node.parent
        vifa = coding_tree.tree_node[vifa_id]
        vifa = vifa.vol
    else:
        vifa = degree_sum
    return gi,degree_sum,vi,vifa


def compute_structural_entropy_of_node(gi, degree_sum, vi, vifa):
    """Calculate node entropy"""
    if degree_sum == 0:
        return 0
    else:
        w1 = gi / degree_sum
    if vifa != 0:
        w2 = vi / vifa
    else:
        w2 = 0.00000001
    if w2 <= 0:
        w2 = 0.00000001
    w3 = w1 * (math.log2(w2))
    return -w3


def reconstruction_graph(T, G, tree_depth):
    """Construction graph"""
    layer_graph = [G]
    partitions = {}
    nmaps = {}
    for l in range(1, tree_depth):
        if tree_depth == 2:
            partition = {frozenset([c for c in n.children]): n.ID
                         for i, n in T.items() if n.child_h == l}
            partition_list = {tuple([c for c in n.children]): n.ID
                         for i, n in T.items() if n.child_h == l}
            partitions[l] = partition_list
        else:

            partition = {frozenset([c for c in n.partition]): n.ID
                         for i, n in T.items() if n.child_h == l}
            partition_child = {tuple([c for c in n.children]): n.ID
                         for i, n in T.items() if n.child_h == l}
            partitions[l] = partition_child

        lg = compressing_graph(layer_graph[-1], partition)  # turn basic view to a quotient graph
        nmap_in = {n: list(partition.values())[n] for n in lg.nodes}
        nmaps[l] = nmap_in
        layer_graph.append(lg)
    # for gnn
    g = layer_graph[tree_depth  - 1]
    nmap = {n: list(partition.values())[n] for n in g.nodes}
    return g,nmap,partitions,nmaps



def compressing_graph(G, partition):
    """Compressing operator"""
    lg = nx.Graph()
    node_map = {}
    for node_set in partition.values():
        lg.add_node(node_set)
        keys = list(partition.keys())[list(partition.values()).index(node_set)]
        for node in keys:
            node_map[node] = node_set
    matrix = np.zeros((len(partition.keys()),len(partition.keys())))

    # Traverse the edges of the original graph and add the edges of the quotient graph
    for u, v in G.edges:
        u_set = node_map[u]
        v_set = node_map[v]
        if u_set != v_set:
            if not lg.has_edge(u_set, v_set):
                matrix[list(partition.values()).index(u_set)][list(partition.values()).index(v_set)] += 1
            else:
                matrix[list(partition.values()).index(u_set)][list(partition.values()).index(v_set)] += 1
    lg = nx.from_numpy_array(matrix)
    return lg



def Updating_graph(coding_tree, nmap, origin_coding_tree):
    """Updating operator"""
    id = origin_coding_tree.root_id
    root_dict = origin_coding_tree.tree_node[id]
    merge_root_id = coding_tree.root_id
    merge_root = coding_tree.tree_node[merge_root_id]
    new_ID = id
    new_root = -1
    for i,n in coding_tree.tree_node.items():
        if n.child_h == merge_root.child_h - 1:
            v = 0
            g = 0
            new_partition = []
            children = set()
            child_h = root_dict.child_h
            for j in n.children:
                id1 = nmap[j]
                g += origin_coding_tree.tree_node[id1].g
                v += origin_coding_tree.tree_node[id1].vol
                children.add(id1)
                new_partition += origin_coding_tree.tree_node[id1].partition
                origin_coding_tree.tree_node[id1].parent = new_ID
            cut_v = n.child_cut
            new_node = PartitionTreeNode(ID=new_ID, partition=new_partition, children=children,
                                         g=g, vol=v, child_h=child_h, child_cut=cut_v)
            new_node.parent = new_root
            origin_coding_tree.tree_node[new_ID] = new_node
            new_ID = next(origin_coding_tree.id_g)
    #updata root node
    v = origin_coding_tree.VOL
    new_partition = []
    children = set()
    child_h = root_dict.child_h + 1
    for k,n in origin_coding_tree.tree_node.items():
        if n.parent == -1:
            children.add(n.ID)
            n.parent = new_ID
            new_partition += n.partition
    cut_v = root_dict.child_cut
    new_node = PartitionTreeNode(ID=new_ID, partition=new_partition, children=children,
                                 g=0, vol=v, child_h=child_h, child_cut=cut_v)
    new_node.parent = None
    origin_coding_tree.tree_node[new_ID] = new_node
    origin_coding_tree.root_id = new_ID
    return origin_coding_tree

def trans_to_adj(graph):
    graph.remove_edges_from(nx.selfloop_edges(graph))
    nodes = range(len(graph.nodes))
    return nx.to_numpy_array(graph, nodelist=nodes)


def upgrade_all_treenode_entropy(tree,tree_high,namp=None,partition=None):
    """updata tree node entropy"""
    matrix_entropy = {}
    reversed_namp_up = None
    node_one = {}
    if tree_high < 2:
        print("Error tree high value")
    elif tree_high == 2:
        node_zero = 0
        node_temp = 0
        for k,v in tree.tree_node.items():
            if v.child_h == 0:
                node_zero += 1
            if v.child_h == 1:
                node_one[v.ID] = node_temp
                node_temp += 1
        mat_1 = np.zeros((node_zero, len(list(node_one.keys()))))
        matrix_entropy[tree_high - 1] = mat_1
    else:
        for i in range(1,tree.tree_node[tree.root_id].child_h):
            total_elements = sum(len(item) for item in list(partition[i].keys()))
            mat_1 = np.zeros((total_elements,len(list(namp[i].keys()))))
            matrix_entropy[i] = mat_1
    for k,v in tree.tree_node.items():
        if v.parent is not None:
            node_p = tree.tree_node[v.parent]
            node_vol = v.vol + 1
            node_g = v.g
            node_p_vol = node_p.vol + 1
            if node_g == 0:
                v.entropy = 0
            else:
                v.entropy = - (node_g / tree.VOL) * math.log2(node_vol / node_p_vol)
    if tree_high == 2:
        for k in node_one.keys():
            for node in tree.tree_node[k].children:
                matrix_entropy[tree_high - 1][node][node_one[k]] = tree.tree_node[node].entropy
    else:
        for i in matrix_entropy.keys():
            reversed_namp = {value: key for key, value in namp[i].items()}
            if i > 1:
                reversed_namp_up = {value: key for key, value in namp[i - 1].items()}
            for nodes in list(partition[i].keys()):
                for node in nodes:
                    if tree.tree_node[node].child_h == 0:
                        matrix_entropy[i][node][reversed_namp[partition[i][nodes]]] = tree.tree_node[node].entropy
                    elif tree.tree_node[node].child_h >= 1 and tree.tree_node[node].child_h < tree.tree_node[tree.root_id].child_h:
                        matrix_entropy[i][reversed_namp_up[node]][reversed_namp[partition[i][nodes]]] = abs(tree.tree_node[node].entropy)
    return tree, matrix_entropy

def get_node_community_onehot(partitions):
    """
    partitions: 原始编码树输出，每层 shape: [节点数, 社区数]，但节点数会变
    返回: List[np.ndarray]，每层 shape: [num_nodes, 当前层社区数]，one-hot
    """
    num_layers = len(partitions)
    num_nodes = partitions[0].shape[0]
    # 路径追踪：每个原始节点在每层的社区编号
    node_paths = []
    for i in range(num_nodes):
        path = []
        idx = i
        for layer in range(num_layers):
            comm_id = torch.argmax(partitions[layer][idx].to_dense()).item()
            path.append(comm_id)
            idx = comm_id
        node_paths.append(path)
    # 生成 one-hot
    node_comm_matrices = []
    for layer in range(num_layers):
        num_community = partitions[layer].shape[1]
        one_hot = np.zeros((num_nodes, num_community))
        for i in range(num_nodes):
            one_hot[i, node_paths[i][layer]] = 1
        node_comm_matrices.append(one_hot)
    return node_comm_matrices


def build_k_coding_tree(matrix, tree_high, pooling_type, tree=None):
    """build coding tree"""
    matrix[np.diag_indices(matrix.shape[0])] = 0
    if tree == None:
        tree = partitionTreeFromMatrix(matrix, tree_high)
        if tree_high == 2:
            namps = {}
            m = 0
            tree, partitions = upgrade_all_treenode_entropy(tree, tree_high)
            for k,v in tree.tree_node.items():
                if v.child_h == 1:
                    namps[m] = v.ID
                    m += 1
            partitions = get_partition_matrix(tree, partitions, namps, tree_high)
        else:
            if tree_high - 1 == 2:
                tree, namps, tree_node = generate_k_tree(matrix, tree, tree_high)
                tree, partitions = upgrade_all_treenode_entropy(tree, tree_high, namps, tree_node)
                partitions = get_partition_matrix(tree, partitions, namps, tree_high)
            elif tree_high <= 1:
                print("Error tree height value")
                return None
            else:
                tree, namps, tree_node = generate_k_tree(matrix,tree, tree_high)
                tree, partitions = upgrade_all_treenode_entropy(tree, tree_high, namps, tree_node)
                partitions = get_partition_matrix(tree, partitions, namps, tree_high)

        partitions = [torch.tensor(value) for value in partitions.values()]
        partitions = get_pooling_partitions(tree_high, partitions, pooling_type)
        for i in range(0, len(partitions)):
            p_indices = torch.nonzero(partitions[i])
            p_values = partitions[i][p_indices[:, 0], p_indices[:, 1]]
            partitions[i] = torch.sparse.FloatTensor(p_indices.t(), p_values, partitions[i].size())
        # 新增：生成适配正负样本池的 one-hot 分布
        node2community = get_node_community_onehot(partitions)
        return tree, partitions,node2community


def get_partition_matrix(tree, matrix_list, namps, tree_high):
    """Get partition matrix"""
    for i in range(len(matrix_list)):
        zero_indices = torch.nonzero(torch.all(torch.tensor(matrix_list[i + 1]) == 0, dim=1)).squeeze()
        if zero_indices.dim() == 0:
            zero_indices = torch.tensor([zero_indices.item()])
        for idx in zero_indices:
            if tree_high > 2:
                if i >= 1:
                    col_idx = tree.tree_node[namps[i][idx.item()]].parent
                    reversed_namp = {value: key for key, value in namps[i + 1].items()}
                else:
                    reversed_namp = {value: key for key, value in namps[i + 1].items()}
                    col_idx = tree.tree_node[idx.item()].parent

                col = reversed_namp[col_idx]
            else:
                reversed_namp = {value: key for key, value in namps.items()}
                col_idx = tree.tree_node[idx.item()].parent
                col = reversed_namp[col_idx]
            matrix_list[i + 1][idx, col] = 1 / len(tree.tree_node[col_idx].children)
    return matrix_list


def get_pooling_partitions(tree_height, partitions, pooling_type):
    if pooling_type == 'entropy':
        for k in range(0, tree_height - 1):
            partitions[k] = partitions[k] / torch.sum(partitions[k], dim=0)
    elif pooling_type == "sum":
        for k in range(0, tree_height - 1):
            partitions[k][partitions[k]>0] = 1
    elif pooling_type == "mean":
        for k in range(0, tree_height - 1):
            partitions[k][partitions[k]>0] = 1
            partitions[k] = partitions[k] / torch.sum(partitions[k], dim=0)
    return partitions

def generate_k_tree(matrix, partitiontree, tree_depth):
    """build k-dimensional coding tree"""
    temp = partitiontree
    nmaps = {}
    partitions = {}
    for i in range(2,tree_depth):
        G = nx.from_numpy_array(matrix)
        reG, nmap, _, _ = reconstruction_graph(temp.tree_node, G, i)

        adj = trans_to_adj(reG)
        adj = (adj + adj.T) / 2
        adj = np.around(adj,decimals=3)
        if adj.all is False:
            print("adjacency matrix contains all zeros")
            return None
        retree = partitionTreeFromMatrix(adj, 2)
        temp = Updating_graph(retree, nmap, temp)
        if i == tree_depth - 1:
            _,_,partitions,nmaps = reconstruction_graph(temp.tree_node,G,tree_depth)
    return temp,nmaps,partitions

if __name__ == '__main__':
    # 生成1000节点的随机邻接矩阵（稀疏无向图）
    num_nodes = 1000
    # 生成对称邻接矩阵，稀疏度可调
    adj = np.random.rand(num_nodes, num_nodes)
    adj = (adj + adj.T) / 2
    adj[adj < 0.98] = 0  # 控制稀疏度
    adj[adj >= 0.98] = 1
    np.fill_diagonal(adj, 0)  # 去除自环
    # 设置编码树参数
    tree_high = 4  # 层数可调
    pooling_type = 'entropy'  # 可选 'entropy', 'sum', 'mean'

    # 构建编码树
    tree, partitions,node2community = build_k_coding_tree(adj, tree_high, pooling_type)

    # 打印结果
    print("编码树节点数：", len(tree.tree_node))
    print("分层社区划分矩阵数量：", len(partitions))
    print("节点分层的映射：", node2community)
    for i, part in enumerate(partitions):
        print(f"第{i+1}层社区划分稀疏矩阵形状：", part.shape)