from itertools import combinations
import random

def build_contrastive_pairs(node2community, max_per_comm=10000, max_neg=100000):
    """
    输入: node2community - 分层社区映射字典 {层数: {节点id: 社区id}}
    输出: 四类样本对字典 {'strong_pos': [...], 'pos': [...], 'neg': [...], 'strong_neg': [...]}
    """
    num_layers = len(node2community)
    num_nodes = len(node2community[0])
    pairs = {'strong_pos': set(), 'pos': set(), 'strong_neg': set(), 'neg': set()}

    ### 1. 强正对 strong_pos：最底层社区内任意节点两两组合
    bottom_layer = num_layers - 1
    comm2nodes = {}
    for nid, cid in node2community[bottom_layer].items():
        comm2nodes.setdefault(cid, []).append(nid)
    count = 0
    for members in comm2nodes.values():
        if len(members) > 1:
            for i, j in combinations(members, 2):
                pairs['strong_pos'].add((i, j))
                count += 1
                if count >= max_per_comm:
                    break
        if count >= max_per_comm:
            break

    ### 2. 正对 pos：中间层社区内组合
    mid_layer = num_layers // 2
    comm2nodes = {}
    for nid, cid in node2community[mid_layer].items():
        comm2nodes.setdefault(cid, []).append(nid)
    count = 0
    for members in comm2nodes.values():
        if len(members) > 1:
            for i, j in combinations(members, 2):
                pairs['pos'].add((i, j))
                count += 1
                if count >= max_per_comm:
                    break
        if count >= max_per_comm:
            break

    ### 3. 强负对 strong_neg：顶层不同社区之间采样，采用随机子集组合，防止爆炸
    top_layer = 0
    comm2nodes = {}
    for nid, cid in node2community[top_layer].items():
        comm2nodes.setdefault(cid, []).append(nid)
    comm_ids = list(comm2nodes.keys())
    count = 0
    for i in range(len(comm_ids)):
        for j in range(i + 1, len(comm_ids)):
            u_list = random.sample(comm2nodes[comm_ids[i]], min(5, len(comm2nodes[comm_ids[i]])))
            v_list = random.sample(comm2nodes[comm_ids[j]], min(5, len(comm2nodes[comm_ids[j]])))
            for u in u_list:
                for v in v_list:
                    pairs['strong_neg'].add((u, v))
                    count += 1
                    if count >= max_per_comm:
                        break
            if count >= max_per_comm:
                break
        if count >= max_per_comm:
            break

    ### 4. 负对 neg：所有层下都不属于同一社区，随机采样判断
    # 可提前构建社区签名向量来加速
    node_signature = {nid: tuple(node2community[l][nid] for l in range(num_layers)) for nid in range(num_nodes)}
    sampled = 0
    while sampled < max_neg:
        i, j = random.sample(range(num_nodes), 2)
        if node_signature[i] != node_signature[j]:
            pairs['neg'].add((i, j))
            sampled += 1

    # 返回列表形式
    return {k: list(v) for k, v in pairs.items()}
