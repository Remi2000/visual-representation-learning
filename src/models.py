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
    """ResNet layout for 96x96 inputs: 3x3 stem, no max-pool, stage widths (w, 2w, 4w, 8w). `blocks` is the number
    of residual blocks per stage: (2, 2, 2, 2) is ResNet-18, (3, 4, 6, 3) ResNet-34."""

    def __init__(self, width=32, stem_stride=1, blocks=(2, 2, 2, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, stem_stride, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        stages, cin = [], width
        for i, n in enumerate(blocks):
            cout = width * 2**i
            stages.append(nn.Sequential(Block(cin, cout, 2 if i else 1), *[Block(cout, cout, 1) for _ in range(n - 1)]))
            cin = cout
        self.stages = nn.ModuleList(stages)
        self.dim = cin

    def maps(self, x):
        """The feature map after each of the four stages."""
        x, out = self.stem(x), []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out

    def forward(self, x):
        """Stage-4 average pool, 8w features: what the SSL loss trains on."""
        return self.maps(x)[-1].mean((2, 3))


def make_encoder(args):
    """The encoder a run's arguments describe (a dict, as stored in config.json and in checkpoints). Runs made
    before --arch existed have no such key and are ResNets."""
    if args.get("arch", "resnet") == "vit":
        from src.vit import ViT
        return ViT(args["vit_dim"], args["vit_depth"], args["vit_heads"], args["patch"], args["drop_path"])
    blocks = [int(n) for n in args.get("blocks", "2,2,2,2").split(",")]  # runs before --blocks are ResNet-18
    return Encoder(args["width"], args["stem_stride"], blocks)


# A readout is a comma-separated list of <stage><pool> tokens, e.g. "2a,3a,4a,4m". For a ViT the four "stages" are
# the token grids after each quarter of its blocks.
POOLS = {
    "a": lambda m: m.mean((2, 3)),  # average over positions
    "m": lambda m: m.amax((2, 3)),  # max
    "s": lambda m: m.flatten(2).std(2),  # standard deviation
}
READOUTS = {"last": "4a", "multi": "2a,3a,4a"}

# Test-time views: the 8 symmetries of the square. 0 is the image itself, 4 its horizontal flip.
# Test-time views, as groups: features are averaged within a group and the groups are concatenated. "flip+d4"
# hands the probe both the upright features and the rotation-averaged ones (twice the dimensions).
TTA = {"none": [[0]], "flip": [[0, 4]], "d4": [list(range(8))], "flip+d4": [[0, 4], list(range(8))]}


def view(x, i):
    if i >= 4:
        x = x.flip(3)
    k = i % 4
    if k == 1:
        return x.transpose(2, 3).flip(2)
    if k == 2:
        return x.flip((2, 3))
    if k == 3:
        return x.transpose(2, 3).flip(3)
    return x


def pooled(maps, readout):
    return torch.cat([POOLS[t[1]](maps[int(t[0]) - 1]) for t in READOUTS.get(readout, readout).split(",")], 1)


class Submission(nn.Module):
    """What gets exported: pooled stage features, averaged over test-time views, then power-normalised.

    size > 96 upscales the image first. Training crops are zoomed in, so objects look larger in training than in
    a full test image; upscaling at test time brings them back to the size the encoder learned on (Touvron et
    al., 2019, "Fixing the train-test resolution discrepancy"). power < 1 (0.5 is the usual choice) compresses
    the heavy right tail of pooled ReLU features.
    """

    def __init__(self, encoder, readout="last", tta="none", power=1.0, size=96):
        super().__init__()
        self.encoder, self.readout, self.tta, self.power, self.size = encoder, readout, tta, power, size

    def forward(self, x):
        if self.size != 96:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        groups = TTA[self.tta]
        feats = {i: pooled(self.encoder.maps(view(x, i)), self.readout) for i in sorted({i for g in groups for i in g})}
        z = torch.cat([sum(feats[i] for i in g) / len(g) for g in groups], 1)
        return z if self.power == 1 else z.clamp_min(0).pow(self.power)


class Ensemble(nn.Module):
    """Several submissions side by side: their features are concatenated."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return torch.cat([m(x) for m in self.members], 1)


def projector(in_dim, hidden, out_dim, layers=2):
    """An MLP with `layers` linear layers; batch norm and ReLU after all but the last."""
    dims = [in_dim] + [hidden] * (layers - 1)
    body = [m for i, o in zip(dims, dims[1:]) for m in (nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU())]
    return nn.Sequential(*body, nn.Linear(dims[-1], out_dim))
