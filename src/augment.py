import io

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.official import MEAN, STD

# From weak to strong. "preserving" keeps more of the colour and global layout; "strong" is the SimCLR paper's
# ImageNet recipe (crops down to 8% of the image, full-strength colour jitter, blur); "standard" sits in between.
PRESETS = {
    "preserving": dict(scale=(0.55, 1.0), jitter=(0.15, 0.15, 0.15, 0.0), jitter_p=0.5, gray_p=0.0, blur_p=0.0),
    "standard": dict(scale=(0.20, 1.0), jitter=(0.4, 0.4, 0.4, 0.1), jitter_p=0.8, gray_p=0.2, blur_p=0.0),
    "strong": dict(scale=(0.08, 1.0), jitter=(0.8, 0.8, 0.8, 0.2), jitter_p=0.8, gray_p=0.2, blur_p=0.5),
}


# Multi-crop: with local views, full-size views cover at least 30% of the image and local ones at most 30%.
LOCAL_SIZE, GLOBAL_SCALE, LOCAL_SCALE = 48, (0.3, 1.0), (0.05, 0.3)


class Rot90(torch.nn.Module):
    """Rotate by a random multiple of 90 degrees (exact, no interpolation)."""

    def forward(self, x):
        return torch.rot90(x, int(torch.randint(4, ())), (-2, -1))


class Degrade(torch.nn.Module):
    """With probability `p`, make the view worse in one way, drawn from `kinds`.

    An encoder trained on clean crops leans on fine detail and loses many points when test images are noisy,
    blurred or downsampled; degrading some views removes that shortcut. The idea, the first three kinds and their
    ranges follow the SwAV track of another team in this course (github.com/DarkPalad1n/stable-challenge-image,
    SWAV-SUMMARY.md section 4.5), where it raised the leaderboard score at an unchanged clean score.

    JPEG compression and salt-and-pepper noise are off by default, so `Degrade(p)` draws exactly what it drew before
    they existed. There is no kind for contrast: the colour jitter covers it, and a model trained without any
    degradation loses under one point at contrast 0.4 (scripts/shift_score.py --extra).
    `level` widens every range at its severe end: 1.5 allows noise up to sigma 0.15 or a third fewer pixels per side.
    Takes and returns a PIL image. All random draws come from torch, like the other augmentations.
    """

    # kind: its parameter at the mild and at the severe end of the range
    RANGES = {
        "noise": (0.02, 0.10),  # Gaussian noise, sigma on the [0, 1] pixel scale
        "blur": (0.5, 2.0),  # Gaussian blur, radius in pixels
        "lowres": (0.75, 0.33),  # shrink each side to this fraction, then back
        "jpeg": (60, 15),  # JPEG quality
        "impulse": (0.01, 0.08),  # fraction of the values set to black or white (salt and pepper)
    }
    DEFAULT_KINDS = ("noise", "blur", "lowres")

    def __init__(self, p, kinds=DEFAULT_KINDS, level=1.0):
        super().__init__()
        unknown = set(kinds) - set(self.RANGES)
        assert kinds and not unknown, f"degradation kinds must come from {list(self.RANGES)}, got {list(kinds)}"
        self.p, self.kinds, self.bounds = p, tuple(kinds), []
        for kind in self.kinds:
            mild, severe = self.RANGES[kind]
            self.bounds.append(sorted((mild, severe * level if severe > mild else severe / level)))

    def forward(self, image):
        if float(torch.rand(())) >= self.p:
            return image
        index, strength = int(torch.randint(len(self.kinds), ())), float(torch.rand(()))
        kind, (low, high) = self.kinds[index], self.bounds[index]
        amount = low + strength * (high - low)
        if kind == "noise":
            pixels = torch.from_numpy(np.asarray(image, dtype=np.float32))
            pixels = pixels + 255 * amount * torch.randn(*image.size[::-1], 3)
            return Image.fromarray(pixels.clamp(0, 255).round().byte().numpy())
        if kind == "blur":
            return image.filter(ImageFilter.GaussianBlur(amount))
        if kind == "lowres":
            small = [max(1, round(side * amount)) for side in image.size]
            return image.resize(small, Image.BILINEAR).resize(image.size, Image.BILINEAR)
        if kind == "jpeg":
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=round(amount))
            return Image.open(buffer).convert("RGB")
        pixels, draw = torch.from_numpy(np.array(image)), torch.rand(*image.size[::-1], 3)
        pixels[draw < amount / 2], pixels[draw > 1 - amount / 2] = 0, 255
        return Image.fromarray(pixels.numpy())


class Mask(torch.nn.Module):
    """With probability `p`, blank out square cells of the view: between 10% and 40% of a 6 x 6 grid.

    Comes after the normalisation, so a blanked cell holds the mean colour of the training data. Like the degraded
    views, this keeps the encoder from relying on any one local detail. Following the same team as `Degrade`, whose
    masked full-size views added 1.9 points on degraded images on top of the degradation (3 seeds).
    """

    GRID, FRACTION = 6, (0.1, 0.4)

    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if float(torch.rand(())) >= self.p:
            return x
        low, high = self.FRACTION
        fraction = low + float(torch.rand(())) * (high - low)
        keep = (torch.rand(self.GRID, self.GRID) >= fraction).to(x.dtype)
        return x * torch.nn.functional.interpolate(keep[None, None], x.shape[-2:], mode="nearest")[0]


def make_transform(preset, rot90=False, size=96, scale=None, degrade=0.0, mask=0.0):
    """The preset's augmentation. `size` and `scale` override the crop for multi-crop views. `degrade` is a
    `Degrade`, or the probability for one with the default kinds."""
    c = PRESETS[preset]
    ops = [T.RandomResizedCrop(size, scale=scale or c["scale"], ratio=(3 / 4, 4 / 3)), T.RandomHorizontalFlip()]
    if c["jitter_p"]:
        ops.append(T.RandomApply([T.ColorJitter(*c["jitter"])], p=c["jitter_p"]))
    if c["gray_p"]:
        ops.append(T.RandomGrayscale(c["gray_p"]))
    if c["blur_p"]:
        kernel = size // 20 * 2 + 1  # about a tenth of the image, odd: 9 at 96 pixels
        ops.append(T.RandomApply([T.GaussianBlur(kernel, sigma=(0.1, 2.0))], p=c["blur_p"]))
    if degrade:
        ops.append(degrade if isinstance(degrade, Degrade) else Degrade(degrade))
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if rot90:
        ops += [T.RandomVerticalFlip(), Rot90()]
    ops.append(T.Normalize(MEAN, STD))  # the evaluator applies the same normalisation before the model
    if mask:
        ops.append(Mask(mask))
    return T.Compose(ops)


class Views(Dataset):
    """Independent augmentations of each image: one stack [count, 3, H, W] per (transform, count) group.

    Labels never reach this class.
    """

    def __init__(self, images, groups):
        self.images, self.groups = images, groups

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return [torch.stack([transform(self.images[i]) for _ in range(count)]) for transform, count in self.groups]
