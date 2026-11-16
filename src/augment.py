import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.official import MEAN, STD

# "standard" is the usual SimCLR recipe; "preserving" keeps more of the colour and global layout.
PRESETS = {
    "standard": dict(scale=(0.20, 1.0), jitter=(0.4, 0.4, 0.4, 0.1), jitter_p=0.8, gray_p=0.2),
    "preserving": dict(scale=(0.55, 1.0), jitter=(0.15, 0.15, 0.15, 0.0), jitter_p=0.5, gray_p=0.0),
}


class Rot90(torch.nn.Module):
    """Rotate by a random multiple of 90 degrees (exact, no interpolation)."""

    def forward(self, x):
        return torch.rot90(x, int(torch.randint(4, ())), (-2, -1))


def make_transform(preset, rot90=False):
    c = PRESETS[preset]
    ops = [T.RandomResizedCrop(96, scale=c["scale"], ratio=(3 / 4, 4 / 3)), T.RandomHorizontalFlip()]
    if c["jitter_p"]:
        ops.append(T.RandomApply([T.ColorJitter(*c["jitter"])], p=c["jitter_p"]))
    if c["gray_p"]:
        ops.append(T.RandomGrayscale(c["gray_p"]))
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if rot90:
        ops += [T.RandomVerticalFlip(), Rot90()]
    ops.append(T.Normalize(MEAN, STD))  # the evaluator applies the same normalisation before the model
    return T.Compose(ops)


class TwoViews(Dataset):
    """Two independent augmentations of each image. Labels never reach this class."""

    def __init__(self, images, transform):
        self.images, self.transform = images, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.transform(self.images[i])
