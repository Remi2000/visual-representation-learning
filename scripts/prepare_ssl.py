"""Prepare a separately labelled SSL experiment dataset.

The original image/label rows remain unchanged. New training images are
appended with label=-1; external class labels never enter the SSL objective.

One-command preparation (from the repository root):
    python -m scripts.prepare_ssl

The first run downloads/caches Tiny ImageNet's training ZIP, selects 5,000
training images, and writes data/ssl_train_v1.parquet. Repeating the
same command reuses the existing output. The training CLI needs no changes:
    python train.py --name ssl_v1_run --data data/ssl_train_v1.parquet

Use only in research settings where these external images are authorized.
No separate run metadata file is created. Existing output is never overwritten
unless --force is explicitly provided.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import random
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_SIZE = (96, 96)
TINY_ARCHIVE_NAME = "tiny-imagenet-200.zip"
TINY_ARCHIVE_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"
TINY_SOURCES = (
    "https://cs231n.stanford.edu/tiny-imagenet-200.zip",
    "https://zenodo.org/records/10720917/files/tiny-imagenet-200.zip?download=1",
)
DEFAULT_OUTPUT = Path("data/ssl_train_v1.parquet")
DEFAULT_CACHE = Path("data/cache")


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the MD5 used by the Tiny ImageNet dataset publisher."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def download_tiny_imagenet(
    cache_dir: Path,
    urls: tuple[str, ...] = TINY_SOURCES,
    expected_md5: str = TINY_ARCHIVE_MD5,
    timeout: int = 60,
) -> Path:
    """Download to a cache once, check checksum, and retry a backup mirror.

    Never use an interrupted or corrupted download. Downloading does not
    extract the archive. The checksum is from the published Tiny ImageNet ZIP.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / TINY_ARCHIVE_NAME
    if target.is_file():
        if md5_file(target) == expected_md5:
            print(f"Using cached archive: {target}")
            return target
        print(f"Removing invalid cached archive: {target}", file=sys.stderr)
        target.unlink()

    failures = []
    for url in urls:
        temporary = cache_dir / (TINY_ARCHIVE_NAME + ".part")
        try:
            print(f"Downloading Tiny ImageNet from {url}", flush=True)
            with urllib.request.urlopen(url, timeout=timeout) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            actual = md5_file(temporary)
            if actual != expected_md5:
                raise ValueError(f"Checksum mismatch: got {actual}, expected {expected_md5}")
            os.replace(temporary, target)
            print(f"Cached verified archive: {target}")
            return target
        except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
            failures.append(f"{url}: {exc}")
            temporary.unlink(missing_ok=True)
    raise RuntimeError(
        "Unable to download a verified Tiny ImageNet archive. "
        "Check Oscar internet access or provide a downloaded ZIP with --tiny-zip. "
        + " | ".join(failures)
    )


def select_sources(paths: list[str], limit: int, seed: int) -> list[str]:
    """Choose a stable subset from image paths without reading class labels."""
    if limit < 0:
        raise ValueError("--limit must be nonnegative")
    unique = sorted(set(paths))
    if not unique:
        raise ValueError("No training images found in this source")
    if limit and limit < len(unique):
        return sorted(random.Random(seed).sample(unique, limit))
    return unique


def load_tiny_imagenet(zip_path: Path, limit: int, seed: int) -> tuple[list[Image.Image], list[str]]:
    """Load only Tiny ImageNet's train split directly from a ZIP."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    images = []
    with zipfile.ZipFile(zip_path) as archive:
        members = [
            name for name in archive.namelist()
            if name.startswith("tiny-imagenet-200/train/")
            and "/images/" in name
            and name.lower().endswith((".jpeg", ".jpg", ".png"))
        ]
        selected = select_sources(members, limit, seed)
        for name in selected:
            with Image.open(io.BytesIO(archive.read(name))) as source:
                images.append(source.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    return images, selected


def load_image_directory(directory: Path, limit: int, seed: int) -> tuple[list[Image.Image], list[str]]:
    """Read a custom image directory; record its origin separately."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Image directory not found: {directory}")
    candidates = [str(p) for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    selected = select_sources(candidates, limit, seed)
    images = []
    for name in selected:
        with Image.open(name) as source:
            images.append(source.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR))
    return images, selected


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    """Prepare a combined train.parquet without changing original rows."""
    if args.limit < 0:
        raise ValueError("--limit must be nonnegative")
    output = args.output
    if output.exists() and not args.force:
        raise FileExistsError(
            f"{output} already exists. Reuse it with train.py --data {output}, "
            "or pass --force to regenerate it."
        )

    if args.extra_dir:
        images, _ = load_image_directory(args.extra_dir, args.limit, args.seed)
    else:
        zip_path = args.tiny_zip or download_tiny_imagenet(args.cache_dir)
        images, _ = load_tiny_imagenet(zip_path, args.limit, args.seed)

    # Delay importing HF datasets so offline image/cache tests stay lightweight.
    from datasets import Dataset, concatenate_datasets
    from src.official import training_data

    official = training_data.load_training_data(str(args.official) if args.official else None)
    if set(official.column_names) != {"image", "label"}:
        raise ValueError("Expected the official image/label dataset schema")
    labelled_before = sum(int(label) != -1 for label in official["label"])
    extra = Dataset.from_dict(
        {"image": images, "label": [-1] * len(images)},
        features=official.features,
    )
    merged = concatenate_datasets([official, extra])
    if len(merged) != len(official) + len(extra):
        raise AssertionError("Image count mismatch")
    if sum(int(label) != -1 for label in merged["label"]) != labelled_before:
        raise AssertionError("Original labelled-image count changed")

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".part")
    try:
        merged.to_parquet(str(partial))
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Dataset ready: {output}")
    print(f"Ready for train.py --data {output}")
    return {"output": str(output), "images": len(merged)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--tiny-zip", type=Path, help="Use a previously downloaded Tiny ImageNet ZIP")
    source.add_argument("--extra-dir", type=Path, help="Use a folder of additional images instead")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Downloaded ZIP cache directory")
    parser.add_argument("--official", type=Path, default=None, help="Override official train.parquet path")
    parser.add_argument("--limit", type=int, default=5000, help="Maximum extra images (0 means all)")
    parser.add_argument("--seed", type=int, default=42, help="Stable sampling seed")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Regenerate an existing prepared output")
    args = parser.parse_args()
    try:
        build_dataset(args)
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
