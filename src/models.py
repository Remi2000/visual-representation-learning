import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.shortcut = None
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + (x if self.shortcut is None else self.shortcut(x)))


class Encoder(nn.Module):
    """ResNet-18 layout for 96x96 inputs: 3x3 stem, no max-pool, stage widths (w, 2w, 4w, 8w).

    readout="last"  -> stage-4 average pool, 8w features (what the SSL loss trains on)
    readout="multi" -> stages 2, 3 and 4 average-pooled and concatenated, 14w features
    """

    def __init__(self, width=32, stem_stride=1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, stem_stride, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        stages, cin = [], width
        for cout, stride in ((width, 1), (2 * width, 2), (4 * width, 2), (8 * width, 2)):
            stages.append(nn.Sequential(Block(cin, cout, stride), Block(cout, cout, 1)))
            cin = cout
        self.stages = nn.ModuleList(stages)
        self.dim = cin

    def forward(self, x, readout="last"):
        x = self.stem(x)
        pooled = []
        for stage in self.stages:
            x = stage(x)
            pooled.append(x.mean((2, 3)))
        return pooled[-1] if readout == "last" else torch.cat(pooled[1:], 1)


class Submission(nn.Module):
    """What gets exported: the encoder with a fixed readout, optionally averaged over a horizontal flip."""

    def __init__(self, encoder, readout="last", tta=False):
        super().__init__()
        self.encoder, self.readout, self.tta = encoder, readout, tta

    def forward(self, x):
        z = self.encoder(x, self.readout)
        if self.tta:
            z = (z + self.encoder(x.flip(3), self.readout)) / 2
        return z


def projector(in_dim, hidden, out_dim):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, out_dim))
