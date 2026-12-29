"""V8 graph classifier for explicit pre-execution authorization evidence."""
import torch
from torch import nn
from torch_geometric.nn import (
    GINConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)


class TrustLockGINV8(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 48, num_classes: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for dim in (input_dim, hidden_dim, hidden_dim):
            self.convs.append(
                GINConv(
                    nn.Sequential(
                        nn.Linear(dim, hidden_dim),
                        nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim),
                    )
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, data):
        x = data.x
        for conv, norm in zip(self.convs, self.norms):
            x = torch.relu(norm(conv(x, data.edge_index)))
        pooled = torch.cat(
            [
                global_add_pool(x, data.batch),
                global_max_pool(x, data.batch),
            ],
            dim=1,
        )
        return self.classifier(pooled)


class TrustLockGINV8Hybrid(nn.Module):
    """GIN logits plus a type-preserving raw graph readout."""

    def __init__(self, input_dim: int, hidden_dim: int = 48, num_classes: int = 2):
        super().__init__()
        self.gin = TrustLockGINV8(input_dim, hidden_dim, num_classes)
        self.readout = nn.Sequential(
            nn.Linear(input_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, data):
        raw_readout = torch.cat(
            [
                global_add_pool(data.x, data.batch),
                global_max_pool(data.x, data.batch),
                global_mean_pool(data.x, data.batch),
            ],
            dim=1,
        )
        return self.gin(data) + self.readout(raw_readout)
