"""TrustLock v5 GIN classifier."""
import torch
from torch import nn
from torch_geometric.nn import GINConv, global_add_pool, global_max_pool


class TrustLockGINV5(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for dim in (input_dim, hidden_dim, hidden_dim):
            self.convs.append(GINConv(nn.Sequential(
                nn.Linear(dim, hidden_dim), nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim))))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))

    def forward(self, data):
        x = data.x
        for conv, norm in zip(self.convs, self.norms):
            x = torch.relu(norm(conv(x, data.edge_index)))
        pooled = torch.cat([global_add_pool(x, data.batch),
                            global_max_pool(x, data.batch)], dim=1)
        return self.classifier(pooled)
