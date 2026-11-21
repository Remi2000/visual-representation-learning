
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.augment import PRESETS, TwoViews, make_transform


@pytest.fixture
def sample_images():
    """Create synthetic images for testing."""
    return [
        Image.new("RGB", (96, 96), color=(120, 80, 40))
        for _ in range(8)
    ]


@pytest.mark.parametrize("mode", list(PRESETS))
def test_augmentation_output(sample_images, mode):
    """Verify each augmentation produces valid model inputs."""
    transform = make_transform(mode)
    output = transform(sample_images[0])

    assert output.shape == (3, 96, 96)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all().item()


@pytest.mark.parametrize("mode", list(PRESETS))
def test_two_views_dataset(sample_images, mode):
    """Verify the dataset returns two views without labels."""
    dataset = TwoViews(sample_images, make_transform(mode))

    assert len(dataset) == 8

    view1, view2 = dataset[0]

    assert view1.shape == (3, 96, 96)
    assert view2.shape == (3, 96, 96)


def test_dataloader_batch(sample_images):
    """Verify that augmented images can be batched."""
    dataset = TwoViews(
        sample_images,
        make_transform("standard"),
    )
    loader = DataLoader(dataset, batch_size=4, shuffle=False)

    view1, view2 = next(iter(loader))

    assert view1.shape == (4, 3, 96, 96)
    assert view2.shape == (4, 3, 96, 96)


def test_invalid_augmentation_mode():
    """Reject unknown augmentation presets."""
    with pytest.raises(ValueError):
        make_transform("unknown")


def test_baseline_presets_unchanged():
    """Protect the original Standard augmentation parameters."""
    assert PRESETS["standard"]["scale"] == (0.20, 1.0)
    assert PRESETS["standard"]["jitter"] == (0.4, 0.4, 0.4, 0.1)
    assert PRESETS["standard"]["jitter_p"] == 0.8
    assert PRESETS["standard"]["gray_p"] == 0.2
    assert PRESETS["standard"]["blur_p"] == 0.0


def test_candidate_presets_change_one_factor():
    """Verify candidate presets differ from Standard in one factor."""
    baseline = PRESETS["standard"]

    expected = {
        "crop35": "scale",
        "jitter25": "jitter",
        "gray0": "gray_p",
    }

    for name, changed_key in expected.items():
        candidate = PRESETS[name]
        changed = {
            key for key in baseline
            if candidate[key] != baseline[key]
        }
        assert changed == {changed_key}
