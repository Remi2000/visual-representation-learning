"""A small vision transformer with the same interface as models.Encoder, so losses, readouts and export need no change.

It follows the encoder of the LeJEPA authors' minimal example (Balestriero & LeCun, 2025): 8-pixel patches,
pre-norm blocks, stochastic depth. Differences, all for this challenge: no class token (the image feature is the
mean of the patch tokens), fixed sine-cosine positions (so the test-time image size can change), and maps() hands
out four intermediate token grids, which play the role of the four ResNet stages in a readout such as 2a,3a,4a,4s.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def positions(h, w, dim, base, device):
    """2D sine-cosine position codes [h * w, dim]. Coordinates are rescaled to the training grid of `base` patches a
    side, so a larger test-time grid samples the same range more finely instead of running past it."""
    freq = torch.exp(torch.arange(dim // 4, device=device) * (-math.log(10000.0) / (dim // 4)))
    ys = (torch.arange(h, device=device) + 0.5) * (base / h)
    xs = (torch.arange(w, device=device) + 0.5) * (base / w)
    y, x = (ys[:, None] * freq).repeat_interleave(w, 0), (xs[:, None] * freq).repeat(h, 1)
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], 1)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, self.scale = heads, (dim // heads) ** -0.5
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)

    def forward(self, x):  # [B, N, D]; written without the batch size so the ONNX export keeps it dynamic
        q, k, v = self.qkv(x).unflatten(2, (3, self.heads, -1)).permute(2, 0, 3, 1, 4).unbind(0)  # [B, heads, N, D/heads]
        if self.training:  # the fused kernel: same result, far less memory than keeping the attention weights
            y = F.scaled_dot_product_attention(q, k, v)
        else:  # plain operations, which is what gets exported
            y = ((q @ k.transpose(2, 3)) * self.scale).softmax(-1) @ v
        return self.proj(y.transpose(1, 2).flatten(2))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, drop_path):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim, eps=1e-6), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.drop_path = drop_path

    def residual(self, y):
        """Stochastic depth: in training, drop this branch for a random subset of the images."""
        if not self.training or self.drop_path == 0:
            return y
        keep = torch.rand(y.shape[0], 1, 1, device=y.device) >= self.drop_path
        return y * keep / (1 - self.drop_path)

    def forward(self, x):
        x = x + self.residual(self.attn(self.norm1(x)))
        return x + self.residual(self.mlp(self.norm2(x)))


class ViT(nn.Module):
    """Patch embedding, `depth` transformer blocks, final layer norm. `dim` must be divisible by 4 and by `heads`."""

    def __init__(self, dim=192, depth=12, heads=3, patch=8, drop_path=0.1, image=96):
        super().__init__()
        assert depth % 4 == 0 and dim % 4 == 0 and dim % heads == 0, "depth and dim must be multiples of 4, dim of heads"
        self.embed = nn.Conv2d(3, dim, patch, patch)
        rates = [drop_path * i / max(1, depth - 1) for i in range(depth)]  # deeper blocks are dropped more often
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, r) for r in rates])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.dim, self.base = dim, image // patch
        self.taps = [depth * (k + 1) // 4 - 1 for k in range(4)]  # the blocks whose outputs maps() returns
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def maps(self, x):
        """Four token grids [B, dim, h, w]: after each quarter of the blocks; the last one is layer-normalised."""
        x = self.embed(x)
        h, w = int(x.shape[2]), int(x.shape[3])  # fixed for a given image size, also in the exported graph
        x = x.flatten(2).transpose(1, 2) + positions(h, w, self.dim, self.base, x.device).to(x.dtype)
        out = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self.taps:
                out.append(x)
        out[-1] = self.norm(out[-1])
        return [t.transpose(1, 2).unflatten(2, (h, w)) for t in out]

    def forward(self, x):
        """Mean of the final patch tokens, `dim` features: what the SSL loss trains on."""
        return self.maps(x)[-1].mean((2, 3))
