
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from src.augment import Degrade, make_transform


def sample_image():
    rng = np.random.default_rng(42)
    pixels = rng.integers(
        0, 256, size=(96, 96, 3), dtype=np.uint8
    )
    return Image.fromarray(pixels)


def test_jpeg_compression():
    image = sample_image()

    # Force the JPEG degradation branch.
    with patch(
        "src.augment.torch.randint",
        return_value=torch.tensor(3),
    ):
        output = Degrade(p=1.0, jpeg=True)(image)

    assert output.mode == "RGB"
    assert output.size == image.size
    assert not np.array_equal(
        np.asarray(image), np.asarray(output)
    )


def test_original_degradation_still_works():
    image = sample_image()

    # Force low-resolution degradation without JPEG.
    with patch(
        "src.augment.torch.randint",
        return_value=torch.tensor(2),
    ):
        output = Degrade(p=1.0, jpeg=False)(image)

    assert output.mode == "RGB"
    assert output.size == image.size


def test_jpeg_transform_output():
    image = sample_image()

    for enabled in [False, True]:
        transform = make_transform(
            "standard",
            degrade=1.0,
            degrade_jpeg=enabled,
        )
        output = transform(image)

        assert output.shape == (3, 96, 96)
        assert output.dtype == torch.float32
        assert torch.isfinite(output).all()
