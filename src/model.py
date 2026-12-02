import torch
import torch.nn as nn


def conv_block(c_in, c_out, k):
    # eps matches Keras. Momentum is the PyTorch default (0.1): Keras' 0.99 makes the running
    # statistics lag badly when an epoch is only a few hundred steps (small data fractions).
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding="same"),
        nn.BatchNorm1d(c_out, eps=1e-3),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class DeepSTARR(nn.Module):
    """PyTorch version of DeepSTARR (de Almeida et al. 2022). Only the first layer is configurable."""

    def __init__(self, n_filters1=256, width1=7, seq_len=249, dropout=0.4):
        super().__init__()
        self.conv1 = conv_block(4, n_filters1, width1)
        self.convs = nn.Sequential(
            conv_block(n_filters1, 60, 3),
            conv_block(60, 60, 5),
            conv_block(60, 120, 3),
        )
        flat = 120 * (seq_len // 16)  # four max-pools of size 2: 249 -> 15
        self.dense = nn.Sequential(
            nn.Linear(flat, 256), nn.BatchNorm1d(256, eps=1e-3), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.BatchNorm1d(256, eps=1e-3), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(256, 2)  # [dev, hk]
        self.reset_parameters()

    def reset_parameters(self):
        # Keras default init: Glorot uniform weights, zero biases
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @property
    def first_layer(self):
        return self.conv1[0]

    def forward(self, x):
        x = self.convs(self.conv1(x))
        return self.head(self.dense(x.flatten(1)))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
