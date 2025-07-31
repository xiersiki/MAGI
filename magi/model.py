import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, GCNConv
import torch.nn.functional as F

from magi.loss import Loss, SoftInfoNCELoss
from magi.loss import MultiContrastiveLoss


class Encoder(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels, base_model=SAGEConv, dropout: float = 0.5, ns: float = 0.5):
        super(Encoder, self).__init__()
        self.base_model = base_model
        self.dropout = dropout
        self.k = len(hidden_channels)
        self.ns = ns

        self.convs = nn.ModuleList()
        self.res_proj = nn.ModuleList()
        self.convs.append(base_model(in_channels, hidden_channels[0]))
        # 第一层残差投影
        if in_channels != hidden_channels[0]:
            self.res_proj.append(nn.Linear(in_channels, hidden_channels[0]))
        else:
            self.res_proj.append(nn.Identity())

        for i in range(1, self.k):
            self.convs.append(base_model(hidden_channels[i-1], hidden_channels[i]))
            # 后续层残差投影
            if hidden_channels[i-1] != hidden_channels[i]:
                self.res_proj.append(nn.Linear(hidden_channels[i-1], hidden_channels[i]))
            else:
                self.res_proj.append(nn.Identity())

        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for proj in self.res_proj:
            if hasattr(proj, 'reset_parameters'):
                proj.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index=None, adjs=None, dropout=True):
        if not adjs:
            for i in range(self.k):
                x_in = x
                if dropout:
                    x = F.dropout(x, p=self.dropout, training=self.training)
                x = self.convs[i](x, edge_index)
                x = F.leaky_relu(x, self.ns)
                # 标准残差连接
                x = x + self.res_proj[i](x_in)
        else:
            for i, (edge_index, _, size) in enumerate(adjs):
                x_in = x
                if dropout:
                    x = F.dropout(x, p=self.dropout, training=self.training)
                x_target = x[:size[1]]
                x = self.convs[i]((x, x_target), edge_index)
                x = F.leaky_relu(x, self.ns)
                x = x + self.res_proj[i](x_in)
        return x


class Model(torch.nn.Module):
    def __init__(self, encoder: Encoder, in_channels: int, project_hidden, activation=nn.PReLU, tau: float = 0.5):
        super(Model, self).__init__()
        self.encoder: Encoder = encoder
        self.tau: float = tau
        self.in_channels = in_channels
        self.project_hidden = project_hidden
        self.activation = activation
        # self.Loss = Loss(temperature=self.tau)
        self.Loss = MultiContrastiveLoss()
        # self.Loss = SoftInfoNCELoss()

        self.project = None
        if self.project_hidden is not None:
            self.project = nn.ModuleList()
            self.activations = nn.ModuleList()
            self.project.extend(
                [nn.Linear(self.in_channels, self.project_hidden[0])])
            self.activations.extend([nn.PReLU(project_hidden[0])])
            for i in range(1, len(self.project_hidden)):
                self.project.extend(
                    [nn.Linear(self.project_hidden[i-1], self.project_hidden[i])])
                self.activations.extend([nn.PReLU(project_hidden[i])])

    def forward(self, x: torch.Tensor, edge_index=None, adjs=None) -> torch.Tensor:
        x = self.encoder(x, edge_index, adjs)
        if self.project is not None:
            for i in range(len(self.project_hidden)):
                x = self.project[i](x)
                x = self.activations[i](x)
        return x

    def loss(self, x: torch.Tensor,  mask_strong_pos, mask_pos, mask_neg, mask_strong_neg):
        loss1= self.Loss(x, mask_strong_pos, mask_pos, mask_neg, mask_strong_neg)
        # loss2= self.Loss(x, mask_pos)
        # loss = 3*loss1 +loss2
        return loss1
