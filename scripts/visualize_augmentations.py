
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.augment import (
    get_augmentation,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from training_data import load_training_data


def denormalize(image):
    """Convert a normalized tensor back to a displayable image."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    image = image * std + mean
    return image.permute(1, 2, 0).clamp(0, 1).numpy()


def main():
    dataset = load_training_data()

    standard = get_augmentation("standard")
    preserving = get_augmentation("preserving")

    # Use fixed examples for reproducible visualization.
    indices = [0, 100, 500, 1000, 2000, 4000]

    fig, axes = plt.subplots(
        len(indices), 5, figsize=(12, 15)
    )

    titles = [
        "Original",
        "Standard 1",
        "Standard 2",
        "Preserving 1",
        "Preserving 2",
    ]

    for row, index in enumerate(indices):
        image = dataset[index]["image"].convert("RGB")

        images = [
            image,
            denormalize(standard(image)),
            denormalize(standard(image)),
            denormalize(preserving(image)),
            denormalize(preserving(image)),
        ]

        for col, img in enumerate(images):
            ax = axes[row, col]
            ax.imshow(img)
            ax.axis("off")

            if row == 0:
                ax.set_title(titles[col])

    output_dir = Path("figures")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "augmentation_comparison.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
