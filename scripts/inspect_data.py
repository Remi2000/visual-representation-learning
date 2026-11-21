
import json
from pathlib import Path

import numpy as np

from src.official import training_data

import hashlib

def main():
    """Inspect training data and create reproducible class splits."""

    # Load the official training dataset.
    dataset = training_data.load_training_data()

    total_images = len(dataset)
    labels = np.asarray(dataset["label"])

    # Separate labeled and unlabeled samples.
    labeled_mask = labels >= 0
    labeled_count = int(labeled_mask.sum())
    unlabeled_count = total_images - labeled_count

    print("Total images:", total_images)
    print("Labeled images:", labeled_count)
    print("Unlabeled images:", unlabeled_count)

    # Find classes actually present in labeled samples.
    classes, counts = np.unique(
        labels[labeled_mask],
        return_counts=True,
    )

    num_classes = len(classes)
    print("Number of labeled classes:", num_classes)

    # The challenge describes 30 classes, but not every
    # class is necessarily represented in labeled samples.
    expected_classes = set(range(30))
    observed_classes = set(int(x) for x in classes)
    missing_classes = sorted(expected_classes - observed_classes)

    print("Missing labeled classes:", missing_classes)

    if num_classes <= 10:
        raise ValueError(
            "Not enough labeled classes for a 10-class locked split."
        )

    # Use a fixed seed for reproducible class splitting.
    seed = 2026
    rng = np.random.default_rng(seed)
    shuffled_classes = rng.permutation(classes)

    # Reserve 10 classes for locked evaluation.
    locked_count = 10

    development_classes = sorted(
        int(x) for x in shuffled_classes[:-locked_count]
    )

    locked_classes = sorted(
        int(x) for x in shuffled_classes[-locked_count:]
    )

    # Validate the class split.
    assert len(development_classes) == num_classes - locked_count
    assert len(locked_classes) == locked_count

    assert not (
        set(development_classes) & set(locked_classes)
    )

    assert (
        set(development_classes) | set(locked_classes)
    ) == observed_classes

    # Count labeled images in each split.
    development_mask = np.isin(
        labels,
        development_classes,
    )
    locked_mask = np.isin(
        labels,
        locked_classes,
    )

    development_images = int(development_mask.sum())
    locked_images = int(locked_mask.sum())

    assert development_images + locked_images == labeled_count

    print("Development classes:", development_classes)
    print("Locked classes:", locked_classes)
    print("Development labeled images:", development_images)
    print("Locked labeled images:", locked_images)

    # Save the split definition for team reproducibility.
    manifest = {
        "seed": seed,
        "total_images": total_images,
        "labeled_images": labeled_count,
        "unlabeled_images": unlabeled_count,
        "number_of_labeled_classes": num_classes,
        "missing_labeled_classes": missing_classes,
        "development_classes": development_classes,
        "locked_classes": locked_classes,
        "development_labeled_images": development_images,
        "locked_labeled_images": locked_images,
        "class_counts": {
            str(int(class_id)): int(count)
            for class_id, count in zip(classes, counts)
        },
    }


    # Record the exact official training data file.
    data_path = Path(training_data.DEFAULT_PATH)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Training data file not found: {data_path}"
        )

    sha256 = hashlib.sha256()
    with data_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    manifest["data_sha256"] = sha256.hexdigest()

    # Create labeled evaluation datasets with disjoint classes.
    dev_indices = np.flatnonzero(development_mask).tolist()
    locked_indices = np.flatnonzero(locked_mask).tolist()

    dev_dataset = dataset.select(dev_indices)
    locked_dataset = dataset.select(locked_indices)

    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    dev_path = output_dir / "probe_dev.parquet"
    locked_path = output_dir / "probe_locked.parquet"

    dev_dataset.to_parquet(str(dev_path))
    locked_dataset.to_parquet(str(locked_path))

    print("Saved:", dev_path)
    print("Saved:", locked_path)
    print("Data SHA-256:", manifest["data_sha256"])


    output_path = Path("split_manifest.json")

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Saved:", output_path)
    print("Dataset inspection completed successfully!")


if __name__ == "__main__":
    main()
