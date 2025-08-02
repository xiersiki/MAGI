import torch
import torch.nn as nn

"""
Loss类：对比学习损失函数（类似InfoNCE/NT-Xent），用于自监督图表示学习。
参数：
    temperature (float): 温度系数，调节分布平滑性。
    scale_by_temperature (bool): 是否对loss乘以温度系数。
    scale_by_weight (bool): 预留参数，未使用。
"""
class Loss(nn.Module):
    def __init__(self, temperature=0.07, scale_by_temperature=True, scale_by_weight=False):
        super(Loss, self).__init__()
        self.temperature = temperature  # 温度系数
        self.scale_by_temperature = scale_by_temperature  # 是否缩放loss
        self.scale_by_weight = scale_by_weight  # 预留参数

    def forward(self, out, mask):
        """
        前向传播，计算对比损失。
        参数：
            out (Tensor): 节点/子图嵌入，shape=[batch_size, feature_dim]
            mask (SparseTensor): 正样本对的稀疏邻接矩阵，row/col为正对索引
        返回：
            loss (Tensor): 平均对比损失
        """
        device = (torch.device('cuda') if out.is_cuda else torch.device('cpu'))  # 选择设备

        row, col, val = mask.storage.row(), mask.storage.col(), mask.storage.value()  # 获取正样本对的索引和值
        row, col, val = row.to(device), col.to(device), val.to(device)  # 移动到相同设备
        batch_size = out.shape[0]  # batch大小

        # 计算所有节点对的相似度（logits）
        dot = torch.matmul(out, out.T)  # 计算内积
        dot = torch.div(dot, self.temperature)  # 温度缩放

        # 数值稳定性处理，减去每行最大值
        logits_max, _ = torch.max(dot, dim=1, keepdim=True)
        dot = dot - logits_max.detach()

        # 构造掩码，去除自身对比（对角线为0，其余为1）
        logits_mask = torch.scatter(
            torch.ones(batch_size, batch_size).to(device),
            1,
            torch.arange(batch_size).view(-1, 1).to(device),
            0
        )

        exp_logits = torch.exp(dot) * logits_mask  # 只对非自身对比做exp
        log_probs = dot - torch.log(exp_logits.sum(1, keepdim=True))  # 计算log-softmax

        if torch.any(torch.isnan(log_probs)):
            raise ValueError("Log_prob has nan!")  # 检查数值稳定性

        labels = row.view(row.shape[0], 1)  # 正样本对的起点索引
        unique_labels, labels_count = labels.unique(dim=0, return_counts=True)  # 唯一起点及其数量
        log_probs = log_probs[row, col]  # 只保留正样本对的log_prob

        log_probs = log_probs.view(-1, 1)  # 调整形状
        loss = torch.zeros_like(unique_labels, dtype=torch.float).to(device)  # 初始化loss
        labels_mapped = (labels == unique_labels.view(1, -1)).nonzero()[:, 1]
        loss.scatter_add_(0, labels_mapped.view(-1, 1), log_probs)
        loss = -1 * loss / labels_count.float().unsqueeze(1)  # 取均值并取负号

        if self.scale_by_temperature:
            loss *= self.temperature  # 可选：对loss乘以温度系数
        loss = loss.mean()  # 所有节点平均
        return loss  # 返回最终损失
    
    
    
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.3, w_strong_pos=2.0, w_pos=0.5, w_neg=0.5, w_strong_neg=0.1):
        super().__init__()
        self.temperature = temperature
        self.w_strong_pos = w_strong_pos
        self.w_pos = w_pos
        # 对于负样本，权重通常用于平衡正负样本，而不是改变其优化方向
        # 我们可以通过调整其在分母中的影响，或者采用不同的损失项来处理负样本
        # 简单起见，我们先让它在InfoNCE中自然体现
        self.w_neg = w_neg # 可以用来加权负样本项的贡献，但更常见的是调整正样本权重
        self.w_strong_neg = w_strong_neg # 同上

    def forward(self, out, mask_strong_pos, mask_pos, mask_neg, mask_strong_neg):
        # 归一化输出，确保点积是余弦相似度
        out = F.normalize(out, dim=1)

        # 计算所有节点对的相似度
        # dot 形状 (N, N)，其中 N 是 out.shape[0]
        dot_product_logits = torch.matmul(out, out.T) / self.temperature

        # 创建一个对角线为负无穷的mask，以排除自身与自身的相似度
        # 这对于InfoNCE是必需的，因为我们不希望模型拉近自己
        # log_softmax 会自动处理这个，但为了清晰起见，我们可以手动做
        
        # 将对角线元素设为负无穷，避免自身比较
        logits_mask = torch.ones_like(dot_product_logits).bool()
        logits_mask.fill_diagonal_(False) # 或者用 ~torch.eye(dot.shape[0], dtype=torch.bool, device=dot.device)

        # 应用mask，并避免对log_softmax产生影响
        # 实际上，log_softmax在计算时会考虑所有项，所以这里不需要手动设为负无穷
        # 我们需要的是一个只包含正样本相似度的项，以及一个包含所有相似度的分母项
        
        # 更标准的InfoNCE损失实现
        # 对于每个anchor，我们希望正样本的相似度最大化，负样本的相似度最小化

        # 注意：这里的 mask_strong_pos, mask_pos, mask_neg, mask_strong_neg
        # 应该是稀疏张量或布尔张量，表示哪些对是特定类型的。

        # 计算 log(sum(exp(sim(anchor, all_others))))
        # log_sum_exp_all = torch.logsumexp(dot_product_logits, dim=1, keepdim=True)
        # 这就是 InfoNCE 的分母项

        # 核心思想：对于每个anchor，它有一个或多个正样本，以及许多负样本（包括in-batch negatives）
        # InfoNCE Loss = - log( exp(sim(anchor, pos)/tau) / sum_{all_samples} exp(sim(anchor, sample)/tau) )

        total_loss = 0.0

        # 处理强正样本对
        if mask_strong_pos.nnz() > 0:
            row_sp = mask_strong_pos.storage.row()
            col_sp = mask_strong_pos.storage.col()
            # 找到对应行中的正样本相似度
            positive_logits_strong = dot_product_logits[row_sp, col_sp]
            
            # 计算每个anchor对应的所有样本的log_sum_exp
            # 注意：这里需要计算的是针对每个 anchor 的所有 possible negative 样本的 exp 值
            # 通常 InfoNCE 的分母是 batch 内所有其他样本，包括正样本自己
            # 这里为了简单起见，我们假设 out 包含了所有我们关注的节点
            
            # For InfoNCE, the numerator is the similarity with the positive sample
            # and the denominator sums over all samples in the batch (including the positive)
            
            # 使用 `F.log_softmax` 可以更简洁地实现 InfoNCE 损失
            # 它需要一个 (N, N) 的 logits 矩阵，然后对每一行进行 softmax
            
            # 将对角线元素设为负无穷，防止与自身比较
            logits_excluding_self = dot_product_logits.clone()
            logits_excluding_self.fill_diagonal_(float('-inf'))
            
            # 计算 log_softmax
            log_softmax_logits = F.log_softmax(logits_excluding_self, dim=1)
            
            # 对于强正样本对，我们希望最大化它们在 log_softmax 中的概率
            # 因此，取对应位置的值并求负平均
            strong_pos_loss = -log_softmax_logits[row_sp, col_sp].mean()
            total_loss += self.w_strong_pos * strong_pos_loss
            
        # 处理正样本对 (与强正样本处理方式相同)
        if mask_pos.nnz() > 0:
            row_p = mask_pos.storage.row()
            col_p = mask_pos.storage.col()
            pos_loss = -log_softmax_logits[row_p, col_p].mean()
            total_loss += self.w_pos * pos_loss

        # 注意：对于负样本，你不需要显式地去最小化它们的相似度，
        # 因为 InfoNCE 损失的结构（通过最大化正样本在所有样本中的相对概率）
        # 会自然而然地推开负样本。
        # 如果你仍然想给负样本一个额外的惩罚项，你可以考虑使用例如铰链损失 (hinge loss) 
        # 或者在InfoNCE的基础上添加margin loss，但通常InfoNCE本身就足够了。
        # 在这里，你的 `mask_neg` 和 `mask_strong_neg` 实际上已经被 `log_softmax_logits` 
        # 的分母项隐式地考虑进去了。如果你直接对它们应用 `-log_softmax_logits[row, col].mean()`
        # 那又会回到之前的错误：尝试最大化负样本的相似度。

        # 重新思考负样本权重：
        # 在InfoNCE中，负样本通常通过“in-batch negatives”隐式地被考虑。
        # 你的 `w_neg` 和 `w_strong_neg` 可能并不适用于这种直接的 InfoNCE 结构。
        # 如果你想给负样本一个额外的损失，它应该是一个惩罚项，鼓励低相似度。
        # 例如： max(0, similarity - margin)
        
        # 暂时移除对负样本的独立 loss 项，因为它与 InfoNCE 冲突。
        # 如果需要，可以重新考虑如何将其作为独立的惩罚项加入，例如：
        # if mask_neg.nnz() > 0:
        #     row_n, col_n = mask_neg.nonzero(as_tuple=True)
        #     neg_similarities = dot_product_logits[row_n, col_n]
        #     # 鼓励负样本相似度小于某个阈值，例如0
        #     neg_loss = F.relu(neg_similarities - 0.0).mean() # 例如，使用一个margin
        #     total_loss += self.w_neg * neg_loss
        
        # 你的 `get_loss` 函数是问题的核心。
        # 让我们假设我们只想用 InfoNCE 优化。那么只需要正样本项。
        # 负样本是通过分母项“自动”被推开的。
        
        # 如果你想保留 w_neg 和 w_strong_neg 的概念，
        # 那么你需要设计一个不同的损失项来处理它们，而不是像正样本一样使用 log_prob。
        # 例如，可以设计成：
        # For negative pairs: loss_neg = max(0, sim(u, v) - margin)
        # For strong negative pairs: loss_strong_neg = max(0, sim(u, v) - margin_strong)
            # 强负样本显式 margin loss 推开
        if mask_strong_neg.nnz() > 0:
            row_sn = mask_strong_neg.storage.row()
            col_sn = mask_strong_neg.storage.col()

            sim_strong_neg = dot_product_logits[row_sn, col_sn]  # 余弦相似度 / temperature

            # 设置 margin，越小越宽松
            margin = 0.2

            # 使用 smooth hinge（连续可导），比 ReLU 更稳定
            # 目标是：sim < margin → loss = 0；sim > margin → 逐渐加罚
            # 方式一：Smooth L1 风格
            # strong_neg_loss = F.softplus(sim_strong_neg - margin).mean()

            # 可选方式二：Squared Hinge Loss（也不错）
            strong_neg_loss = torch.mean((F.relu(sim_strong_neg - margin)) ** 2)

            total_loss += self.w_strong_neg * strong_neg_loss


        # 但最常见和直接的对比学习损失就是 InfoNCE。
        # 如果你的“强正”和“正”样本对的定义足够好，
        # 并且“负”和“强负”样本对被用作 in-batch negatives 或明确的 hard negatives，
        # 那么仅优化正样本的 InfoNCE 损失就足够了。
        
        # 总结一下，最根本的修改是：
        # 1. 确保 `out` 是 L2 归一化的。
        # 2. 负样本的损失项应该鼓励它们之间的距离增大，而不是减小。
        #    你当前的 `get_loss(mask_neg, self.w_neg)` 实际上是鼓励负样本相似度增大的。

        return total_loss
    
class SoftInfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, out, mask):
        """
        mask: SparseTensor，row/col为正样本对索引，value为权重（sim_matrix[row, col]）
        """
        device = out.device
        row, col, value = mask.storage.row(), mask.storage.col(), mask.storage.value()
        row, col, value = row.to(device), col.to(device), value.to(device)
        batch_size = out.shape[0]
        dot = torch.matmul(out, out.T) / self.temperature
        logits_mask = torch.ones_like(dot) - torch.eye(batch_size, device=device)
        exp_logits = torch.exp(dot) * logits_mask
        log_probs = dot - torch.log(exp_logits.sum(1, keepdim=True))
        log_prob = log_probs[row, col]
        weighted_log_prob = value * log_prob
        loss = -weighted_log_prob.mean()
        return loss