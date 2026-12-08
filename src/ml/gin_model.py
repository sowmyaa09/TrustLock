"""Graph Isomorphism Network for TrustLock classification."""

import torch
import torch.nn.functional as F

from torch.nn import Linear, BatchNorm1d, ReLU, Dropout
from torch_geometric.nn import GINConv, global_mean_pool


class TrustLockGIN(torch.nn.Module):

    def __init__(
        self,
        input_dim=12,
        hidden_dim=64,
        num_classes=3,
        dropout=0.3
    ):
        super().__init__()

        self.input_dim = input_dim

        self.conv1 = GINConv(
            torch.nn.Sequential(
                Linear(input_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim)
            )
        )

        self.bn1 = BatchNorm1d(hidden_dim)

        self.conv2 = GINConv(
            torch.nn.Sequential(
                Linear(hidden_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim)
            )
        )

        self.bn2 = BatchNorm1d(hidden_dim)

        self.conv3 = GINConv(
            torch.nn.Sequential(
                Linear(hidden_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim)
            )
        )

        self.bn3 = BatchNorm1d(hidden_dim)

        self.dropout = Dropout(dropout)

        self.classifier = torch.nn.Sequential(
            Linear(hidden_dim, hidden_dim // 2),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        batch = data.batch

        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        x = global_mean_pool(x, batch)
        x = self.dropout(x)

        return self.classifier(x)