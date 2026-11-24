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
    """Apply noise, blur, low resolution, or optional JPEG compression."""

    NOISE_SIGMA = (0.02, 0.10)
    BLUR_RADIUS = (0.5, 2.0)
    SCALE = (0.33, 0.75)

    def __init__(self, p, jpeg=False):
        super().__init__()
        self.p = p
        self.jpeg = jpeg

    def forward(self, image):
        if float(torch.rand(())) >= self.p:
            return image

        num_types = 4 if self.jpeg else 3
        kind = int(torch.randint(num_types, ()))
        strength = float(torch.rand(()))

        # Optional JPEG compression
        if kind == 3:
            quality = int(30 + 55 * strength)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)

            with Image.open(buffer) as compressed:
                return compressed.convert("RGB")

        low, high = (
            self.NOISE_SIGMA,
            self.BLUR_RADIUS,
            self.SCALE
        )[kind]

        amount = low + strength * (high - low)

        # Gaussian noise
        if kind == 0:
            pixels = torch.from_numpy(
                np.asarray(image, dtype=np.float32)
            )
            pixels = pixels + 255 * amount * torch.randn(
                *image.size[::-1], 3
            )
            return Image.fromarray(
                pixels.clamp(0, 255).round().byte().numpy()
            )

        # Gaussian blur
        if kind == 1:
            return image.filter(
                ImageFilter.GaussianBlur(amount)
            )

        # Low resolution
        small = [
            max(1, round(side * amount))
            for side in image.size
        ]

        return image.resize(
            small, Image.BILINEAR
        ).resize(
            image.size, Image.BILINEAR
        )

def make_transform(preset, rot90=False, size=96, scale=None, degrade=0.0, degrade_jpeg=False):
    """The preset's augmentation. `size` and `scale` override the crop for multi-crop views."""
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
        ops.append(Degrade(degrade, jpeg=degrade_jpeg))
    ops += [T.ToImage(), T.ToDtype(torch.float32, scale=True)]
    if rot90:
        ops += [T.RandomVerticalFlip(), Rot90()]
    ops.append(T.Normalize(MEAN, STD))  # the evaluator applies the same normalisation before the model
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
