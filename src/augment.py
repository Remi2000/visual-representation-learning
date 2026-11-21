
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.official import MEAN, STD


# Baseline and controlled augmentation experiments.
PRESETS = {
    "preserving": dict(
        scale=(0.55, 1.0),
        jitter=(0.15, 0.15, 0.15, 0.0),
        jitter_p=0.5,
        gray_p=0.0,
        blur_p=0.0,
    ),
    "standard": dict(
        scale=(0.20, 1.0),
        jitter=(0.4, 0.4, 0.4, 0.1),
        jitter_p=0.8,
        gray_p=0.2,
        blur_p=0.0,
    ),
    "strong": dict(
        scale=(0.08, 1.0),
        jitter=(0.8, 0.8, 0.8, 0.2),
        jitter_p=0.8,
        gray_p=0.2,
        blur_p=0.5,
    ),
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
    """Rotate by a random multiple of 90 degrees."""

    def forward(self, x):
        k = int(torch.randint(4, ()).item())
        return torch.rot90(x, k, (-2, -1))


def make_transform(preset, rot90=False):
    """Build the image augmentation pipeline."""

    if preset not in PRESETS:
        raise ValueError(f"Unknown augmentation preset: {preset}")

    c = PRESETS[preset]

    ops = [
        T.RandomResizedCrop(
            96,
            scale=c["scale"],
            ratio=(3 / 4, 4 / 3),
        ),
        T.RandomHorizontalFlip(),
    ]

    if c["jitter_p"]:
        ops.append(
            T.RandomApply(
                [T.ColorJitter(*c["jitter"])],
                p=c["jitter_p"],
            )
        )

    if c["gray_p"]:
        ops.append(T.RandomGrayscale(c["gray_p"]))

    if c["blur_p"]:
        ops.append(
            T.RandomApply(
                [T.GaussianBlur(9, sigma=(0.1, 2.0))],
                p=c["blur_p"],
            )
        )

    ops += [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
    ]

    if rot90:
        ops += [
            T.RandomVerticalFlip(),
            Rot90(),
        ]

    ops.append(T.Normalize(MEAN, STD))

    return T.Compose(ops)


def get_augmentation(mode="standard"):
    """Provide the Coding 1 augmentation interface."""

    return make_transform(mode)


class TwoViews(Dataset):
    """Return two independently augmented image views."""

    def __init__(self, images, transform):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]

        return self.transform(image), self.transform(image)
