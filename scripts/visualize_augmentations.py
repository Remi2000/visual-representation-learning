
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.augment import make_transform
from src.official import MEAN, STD, training_data


def denormalize(image):
    """Convert a normalized tensor back to a displayable image."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    image = image * std + mean
    return image.permute(1, 2, 0).clamp(0, 1).numpy()


def main():
    """Visualize the baseline and candidate augmentations."""
    dataset = training_data.load_training_data()

    modes = [
        "standard",
        "preserving",
        "crop35",
        "jitter25",
        "gray0",
    ]

    transforms_by_mode = {
        mode: make_transform(mode)
        for mode in modes
    }

    indices = [0, 100, 500, 1000, 2000, 4000]

    fig, axes = plt.subplots(
        len(indices),
        len(modes) + 1,
        figsize=(15, 14),
    )

    for row, index in enumerate(indices):
        image = dataset[index]["image"].convert("RGB")

        axes[row, 0].imshow(image)
        axes[row, 0].set_title("Original" if row == 0 else "")
        axes[row, 0].axis("off")

        for col, mode in enumerate(modes, start=1):
            augmented = transforms_by_mode[mode](image)
            axes[row, col].imshow(denormalize(augmented))
            axes[row, col].axis("off")

            if row == 0:
                axes[row, col].set_title(mode)

    output_dir = Path("figures")
    output_dir.mkdir(exist_ok=True)

    output_path = output_dir / "augmentation_comparison.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()

    print("Saved:", output_path)


if __name__ == "__main__":
    main()
