import random
import torch
import numpy as np
from tqdm import tqdm
from torch_sparse import SparseTensor
from sklearn.cluster import SpectralClustering
from sklearn.cluster import KMeans
try:
    from sklearnex import patch_sklearn
except:
    def patch_sklearn(): return

from magi.clustering_metric import clustering_metrics
from magi.batch_kmeans_cuda import kmeans


"""
get_sim函数
功能：
    对输入的节点 batch 在图 adj 上进行多次随机游走，统计每个节点游走到的节点及其次数，
    构建子图的稀疏邻接矩阵 adj_batch，用于后续正负样本的采样。
参数：
    batch (Tensor): 节点索引列表。
    adj (SparseTensor): 输入的稀疏邻接矩阵。
    wt (int): 随机游走次数。
    wl (int): 随机游走长度。
返回：
    batch (Tensor): 输入节点索引（可能有去重）。
    adj_batch (SparseTensor): 采样得到的子图邻接矩阵。
"""
def get_sim(batch, adj, wt=20, wl=3):
    rowptr, col, _ = adj.csr()  # 获取稀疏邻接矩阵的CSR格式（未直接用到）
    batch_size = batch.shape[0]  # 当前batch的节点数
    batch_repeat = batch.repeat(wt)  # 将batch重复wt次，作为随机游走的起点
    rw = adj.random_walk(batch_repeat, wl)[:, 1:]  # 对每个起点做wl步随机游走，去掉起点本身

    if not isinstance(rw, torch.Tensor):  # 兼容不同返回类型
        rw = rw[0]
    rw = rw.t().reshape(-1, batch_size).t()  # 整理为[batch_size, wt*wl]的矩阵

    row, col, val = [], [], []  # 用于存储子图的边信息
    for i in range(batch.shape[0]):  # 遍历每个batch节点
        rw_nodes, rw_times = torch.unique(rw[i], return_counts=True)  # 统计游走到的节点及出现次数
        row += [batch[i].item()] * rw_nodes.shape[0]  # 起点重复，表示多条边
        col += rw_nodes.tolist()  # 终点节点
        val += rw_times.tolist()  # 边的权重为出现次数

    unique_nodes = list(set(row + col))  # 子图中所有出现过的节点
    subg2g = dict(zip(unique_nodes, list(range(len(unique_nodes)))))  # 建立子图节点到新索引的映射

    row = [subg2g[x] for x in row]  # 映射到子图新索引
    col = [subg2g[x] for x in col]
    idx = torch.tensor([subg2g[x] for x in batch.tolist()])  # batch节点在子图中的新索引

    adj_ = SparseTensor(row=torch.LongTensor(row), col=torch.LongTensor(col), value=torch.tensor(val),
                        sparse_sizes=(len(unique_nodes), len(unique_nodes)))  # 构造子图稀疏邻接矩阵

    adj_batch, _ = adj_.saint_subgraph(idx)  # 提取以batch为锚点的子图
    adj_batch = adj_batch.set_diag(0.)  # 去除自环
    # src, dst = dict_r[idx[adj_batch.storage.row()[3].item()].item()], dict_r[idx[adj_batch.storage.col()[3].item()].item()]
    return batch, adj_batch  # 返回batch和子图邻接矩阵


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def clustering(feature, n_clusters, true_labels, kmeans_device='cpu', batch_size=100000, tol=1e-4, device=torch.device('cuda:0'), spectral_clustering=False):
    if spectral_clustering:
        if isinstance(feature, torch.Tensor):
            feature = feature.numpy()
        print("spectral clustering on cpu...")
        patch_sklearn()
        Cluster = SpectralClustering(
            n_clusters=n_clusters, affinity='precomputed', random_state=0)
        f_adj = np.matmul(feature, np.transpose(feature))
        predict_labels = Cluster.fit_predict(f_adj)
    else:
        if kmeans_device == 'cuda':
            if isinstance(feature, np.ndarray):
                feature = torch.tensor(feature)
            print("kmeans on gpu...")
            predict_labels, _ = kmeans(
                X=feature, num_clusters=n_clusters, batch_size=batch_size, tol=tol, device=device)
            predict_labels = predict_labels.numpy()
        else:
            if isinstance(feature, torch.Tensor):
                feature = feature.numpy()
            print("kmeans on cpu...")
            patch_sklearn()
            Cluster = KMeans(n_clusters=n_clusters, max_iter=10000, n_init=20)
            predict_labels = Cluster.fit_predict(feature)

    cm = clustering_metrics(true_labels, predict_labels)
    acc, nmi, adjscore, fms, f1_macro, f1_micro = cm.evaluationClusterModelFromLabel(
        tqdm)
    return acc, nmi, adjscore, f1_macro, f1_micro

"""
get_mask函数
功能：
    根据输入的稀疏邻接矩阵 adj，计算每条边的权重与其对应节点的均值的差值，
    只保留大于-1e-10的边，生成一个新的稀疏邻接矩阵 adj_。
参数：
    adj (SparseTensor): 输入的稀疏邻接矩阵。
返回：
    adj_ (SparseTensor): 经过掩码筛选后的稀疏邻接矩阵，只包含“正样本”边。
"""
def get_mask(adj):
    batch_mean = adj.mean(dim=1)  # 计算每个节点所有出边的平均权重
    mean = batch_mean[torch.LongTensor(adj.storage.row())]  # 获取每条边起点的平均权重
    mask = (adj.storage.value() - mean) > - 1e-10  # 只保留权重大于均值-1e-10的边
    row = adj.storage.row()[mask]  # 筛选后的边的起点
    col = adj.storage.col()[mask]  # 筛选后的边的终点
    val = adj.storage.value()[mask]  # 筛选后的边的权重
    adj_ = SparseTensor(row=row, col=col, value=val,  # 构造新的稀疏邻接矩阵
                        sparse_sizes=(adj.size(0), adj.size(1)))
    return adj_  # 返回新的稀疏邻接矩阵


def scale(z: torch.Tensor):
    zmax = z.max(dim=1, keepdim=True)[0]
    zmin = z.min(dim=1, keepdim=True)[0]
    z_std = (z - zmin) / ((zmax - zmin) + 1e-20)
    z_scaled = z_std
    return z_scaled
