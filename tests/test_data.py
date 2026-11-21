
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.augment import get_augmentation
from src.data import SSLDataset, create_dataloader


@pytest.fixture
def sample_data():
    """Create synthetic images without using official training data."""
    image = Image.new("RGB", (96, 96), color=(120, 80, 40))
    return [{"image": image, "label": -1} for _ in range(8)]


@pytest.mark.parametrize("mode", ["standard", "preserving"])
def test_augmentation_output(mode):
    """Check output shape, dtype, and finite values."""
    image = Image.new("RGB", (96, 96), color=(120, 80, 40))
    transform = get_augmentation(mode)

    result = transform(image)

    assert result.shape == (3, 96, 96)
    assert result.dtype == torch.float32
    assert torch.isfinite(result).all().item()


@pytest.mark.parametrize("mode", ["standard", "preserving"])
def test_dataset_returns_two_views(sample_data, mode):
    """SSL training should receive two image views, not labels."""
    dataset = SSLDataset(
        data=sample_data,
        transform=get_augmentation(mode),
    )

    assert len(dataset) == 8

    views = dataset[0]
    assert isinstance(views, tuple)
    assert len(views) == 2

    view1, view2 = views
    assert view1.shape == (3, 96, 96)
    assert view2.shape == (3, 96, 96)


def test_dataloader_batch(sample_data):
    """Check that image views can be batched together."""
    dataset = SSLDataset(
        data=sample_data,
        transform=get_augmentation("standard"),
    )

    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    view1, view2 = next(iter(loader))

    assert view1.shape == (4, 3, 96, 96)
    assert view2.shape == (4, 3, 96, 96)


def test_invalid_augmentation_mode():
    """Reject unsupported augmentation configurations."""
    with pytest.raises(ValueError):
        get_augmentation("unknown")


def test_no_label_leakage(sample_data):
    """Verify that labels are not returned by the SSL dataset."""
    dataset = SSLDataset(
        data=sample_data,
        transform=get_augmentation("standard"),
    )

    result = dataset[0]
    assert len(result) == 2
    assert all(isinstance(view, torch.Tensor) for view in result)
