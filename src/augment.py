
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_augmentation(mode="standard"):
    """Build image augmentations for SSL training."""

    if mode == "standard":
        crop_scale = (0.20, 1.00)
        jitter_strength = 0.4
        jitter_probability = 0.8
        hue = 0.1
        grayscale_probability = 0.2

    elif mode == "preserving":
        crop_scale = (0.55, 1.00)
        jitter_strength = 0.15
        jitter_probability = 0.5
        hue = 0.0
        grayscale_probability = 0.0

    else:
        raise ValueError(
            f"Unknown augmentation mode: {mode}"
        )

    transform = transforms.Compose([
        transforms.RandomResizedCrop(
            size=96,
            scale=crop_scale,
            ratio=(0.75, 1.33),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=jitter_strength,
                    contrast=jitter_strength,
                    saturation=jitter_strength,
                    hue=hue,
                )
            ],
            p=jitter_probability,
        ),
        transforms.RandomGrayscale(
            p=grayscale_probability
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    return transform
