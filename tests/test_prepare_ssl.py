"""Offline tests: network download is mocked, never fetch 248 MB in CI."""

import hashlib
import io
import zipfile
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from scripts.prepare_ssl import (
    download_tiny_imagenet,
    load_tiny_imagenet,
    select_sources,
)


def make_tiny_zip(path):
    with zipfile.ZipFile(path, "w") as archive:
        for index in range(4):
            pixels = np.full((64, 64, 3), index * 55, dtype=np.uint8)
            image = Image.fromarray(pixels, "RGB")
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG")
            archive.writestr(
                f"tiny-imagenet-200/train/n000/images/im_{index}.JPEG", buffer.getvalue()
            )
        archive.writestr("tiny-imagenet-200/val/val_annotations.txt", "ignored")
    return path


def test_select_sources_reproducible_and_no_duplicates():
    names = [f"sample_{i}" for i in range(100)]
    assert select_sources(names, 12, 42) == select_sources(names, 12, 42)
    assert len(set(select_sources(names, 12, 42))) == 12
    assert select_sources(names, 12, 42) != select_sources(names, 12, 43)


def test_select_sources_validation():
    with pytest.raises(ValueError):
        select_sources([], 5, 42)
    with pytest.raises(ValueError):
        select_sources(["a"], -1, 42)


def test_zip_uses_train_split_only(tmp_path):
    tiny_zip = make_tiny_zip(tmp_path / "tiny.zip")
    images, selected = load_tiny_imagenet(tiny_zip, 2, 42)
    assert len(images) == len(selected) == 2
    assert all("/train/" in name for name in selected)
    assert all(image.size == (96, 96) and image.mode == "RGB" for image in images)


def test_download_then_reuse_cached_archive(tmp_path):
    archive = make_tiny_zip(tmp_path / "tiny.zip")
    payload = archive.read_bytes()
    expected_md5 = hashlib.md5(payload).hexdigest()
    cache = tmp_path / "cache"
    with patch("scripts.prepare_ssl.urllib.request.urlopen", return_value=io.BytesIO(payload)) as mock:
        saved = download_tiny_imagenet(cache, urls=("https://example.org/file.zip",), expected_md5=expected_md5)
        assert saved.read_bytes() == payload
        assert mock.call_count == 1
        assert download_tiny_imagenet(cache, urls=("https://example.org/file.zip",), expected_md5=expected_md5) == saved
        assert mock.call_count == 1  # no second download


def test_bad_download_cleanup_and_fallback(tmp_path):
    archive = make_tiny_zip(tmp_path / "tiny.zip")
    good = archive.read_bytes()
    expected_md5 = hashlib.md5(good).hexdigest()
    with patch("scripts.prepare_ssl.urllib.request.urlopen", side_effect=[io.BytesIO(b"invalid"), io.BytesIO(good)]) as mock:
        saved = download_tiny_imagenet(
            tmp_path / "cache", urls=("https://bad.test", "https://good.test"), expected_md5=expected_md5
        )
    assert saved.read_bytes() == good
    assert not (tmp_path / "cache" / "tiny-imagenet-200.zip.part").exists()
    assert mock.call_count == 2


def test_existing_output_is_not_overwritten_without_force(tmp_path):
    from argparse import Namespace

    from scripts.prepare_ssl import build_dataset

    output = tmp_path / "prepared.parquet"
    output.write_bytes(b"existing-output")
    args = Namespace(output=output, force=False, limit=5000)
    with pytest.raises(FileExistsError, match="already exists"):
        build_dataset(args)
    assert output.read_bytes() == b"existing-output"
