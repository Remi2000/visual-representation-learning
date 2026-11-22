import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.official import MEAN, STD

# From weak to strong. "preserving" keeps more of the colour and global layout; "strong" is the SimCLR paper's
# ImageNet recipe (crops down to 8% of the image, full-strength colour jitter, blur); "standard" sits in between.
PRESETS = {
    "preserving": dict(scale=(0.55, 1.0), jitter=(0.15, 0.15, 0.15, 0.0), jitter_p=0.5, gray_p=0.0, blur_p=0.0),
    "standard": dict(scale=(0.20, 1.0), jitter=(0.4, 0.4, 0.4, 0.1), jitter_p=0.8, gray_p=0.2, blur_p=0.0),
    "strong": dict(scale=(0.08, 1.0), jitter=(0.8, 0.8, 0.8, 0.2), jitter_p=0.8, gray_p=0.2, blur_p=0.5),
        "crop35": dict(
        scale=(0.35, 1.0),
        jitter=(0.4, 0.4, 0.4, 0.1),
        jitter_p=0.8,
        gray_p=0.2,
        blur_p=0.0,
    ),
    "jitter25": dict(
        scale=(0.20, 1.0),
        jitter=(0.25, 0.25, 0.25, 0.1),
        jitter_p=0.8,
        gray_p=0.2,
        blur_p=0.0,
    ),
    "gray0": dict(
        scale=(0.20, 1.0),
        jitter=(0.4, 0.4, 0.4, 0.1),
        jitter_p=0.8,
        gray_p=0.0,
        blur_p=0.0,
    ),
}


class Rot90(torch.nn.Module):
    """Rotate by a random multiple of 90 degrees (exact, no interpolation)."""

    def forward(self, x):
        return torch.rot90(x, int(torch.randint(4, ())), (-2, -1))


def make_transform(preset, rot90=False):
    """Build an augmentation pipeline from a named preset."""
    if preset not in PRESETS:
        raise ValueError(
            f"Unknown augmentation preset: {preset}. "
            f"Available presets: {list(PRESETS)}"
        )

    c = PRESETS[preset]

    ops = [T.RandomResizedCrop(96, scale=c["scale"], ratio=(3 / 4, 4 / 3)), T.RandomHorizontalFlip()]
    if c["jitter_p"]:
        ops.append(T.RandomApply([T.ColorJitter(*c["jitter"])], p=c["jitter_p"]))
    if c["gray_p"]:
        ops.append(T.RandomGrayscale(c["gray_p"]))
    if c["blur_p"]:
        ops.append(T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=c["blur_p"]))
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if rot90:
        ops += [T.RandomVerticalFlip(), Rot90()]
    ops.append(T.Normalize(MEAN, STD))  # the evaluator applies the same normalisation before the model
    return T.Compose(ops)


class MultiViews(Dataset):
    """Independent full-size augmentations of each image, without labels."""

    def __init__(self, images, transform, views=2):
        self.images, self.transform, self.views = images, transform, views

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return tuple(self.transform(self.images[i]) for _ in range(self.views))


class TwoViews(MultiViews):
    """Two-view interface for existing SimCLR/VICReg callers."""


def get_augmentation(mode="standard"):
    """Backward-compatible interface for Coding 1."""
    return make_transform(mode)
