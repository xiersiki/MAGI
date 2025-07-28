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
        loss.scatter_add_(0, labels, log_probs)  # 按起点聚合log_prob
        loss = -1 * loss / labels_count.float().unsqueeze(1)  # 取均值并取负号

        if self.scale_by_temperature:
            loss *= self.temperature  # 可选：对loss乘以温度系数
        loss = loss.mean()  # 所有节点平均
        return loss  # 返回最终损失