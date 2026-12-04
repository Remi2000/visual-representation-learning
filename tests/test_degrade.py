import numpy as np
import torch
from PIL import Image

from scripts.shift_score import EXTRA, SHIFTS, score
from src.augment import Degrade, Mask, make_transform


def image(h=96, w=96, seed=0):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_degrade_changes_the_view_and_keeps_its_format():
    im, degrade = image(60, 80), Degrade(1.0)
    assert Degrade(0.0)(im) is im
    for _ in range(30):  # all three kinds come up
        out = degrade(im)
        assert out.size == im.size and out.mode == "RGB" and np.asarray(out).tobytes() != np.asarray(im).tobytes()


def test_every_kind_changes_the_view_at_every_level():
    im = image(60, 80)
    for kind in Degrade.RANGES:
        for level in (1.0, 1.5):
            outs = [Degrade(1.0, [kind], level)(im) for _ in range(10)]
            assert all(out.size == im.size and out.mode == "RGB" for out in outs)
            assert all(np.asarray(out).tobytes() != np.asarray(im).tobytes() for out in outs)


def test_default_kinds_and_level_keep_the_original_ranges():
    assert Degrade(0.3).bounds == [[0.02, 0.10], [0.5, 2.0], [0.33, 0.75]]  # runs made before the options existed
    wider = Degrade(0.3, ["noise", "lowres", "jpeg"], level=2).bounds
    assert wider == [[0.02, 0.20], [0.165, 0.75], [7.5, 60]]  # only the severe end moves


def test_unknown_kind_is_refused():
    try:
        Degrade(0.3, ["noise", "jpg"])
    except AssertionError as error:
        assert "jpg" in str(error)
    else:
        raise AssertionError("an unknown kind was accepted")


def test_degrade_is_repeatable_under_a_seed():
    torch.manual_seed(3)
    a = np.asarray(Degrade(1.0)(image()))
    torch.manual_seed(3)
    assert (a == np.asarray(Degrade(1.0)(image()))).all()


def test_transform_degrades_only_when_asked():
    assert not any(isinstance(t, Degrade) for t in make_transform("standard").transforms)
    out = make_transform("standard", degrade=1.0, size=48, scale=(0.05, 0.3))(image())
    assert out.shape == (3, 48, 48) and out.dtype == torch.float32


def test_mask_blanks_whole_cells_and_only_when_asked():
    x = torch.ones(3, 96, 96)
    assert Mask(0.0)(x) is x and not any(isinstance(t, Mask) for t in make_transform("standard").transforms)
    for _ in range(20):
        out = Mask(1.0)(x)
        cells = out[0].reshape(6, 16, 6, 16).permute(0, 2, 1, 3).reshape(36, -1)
        assert ((cells == 0).all(1) | (cells == 1).all(1)).all() and (out[0] == out[1]).all()
    blanked = torch.stack([(Mask(1.0)(x) == 0).float().mean() for _ in range(400)])
    assert 0.2 < blanked.mean() < 0.3 and blanked.max() <= 0.75
    assert make_transform("standard", mask=1.0, size=48)(image()).shape == (3, 48, 48)


def test_every_shift_keeps_the_image_format():
    for shift in [*SHIFTS.values(), *EXTRA.values()]:
        out = shift(image(), np.random.default_rng(0))
        assert out.size == (96, 96) and out.mode == "RGB"


def test_score_is_high_for_separable_features_and_at_chance_for_noise():
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(6), 25)
    domain = np.where(y < 3, "a", "b")
    separable = np.eye(6)[y] * 4 + rng.normal(size=(150, 6))
    assert score(separable, y, domain) > 0.9
    assert score(rng.normal(size=(150, 6)), y, domain) < 0.5  # chance is 1/3 inside each domain


def test_deeper_encoder_keeps_the_resnet18_layout_as_default():
    from src.models import Encoder, make_encoder
    count = lambda m: sum(p.numel() for p in m.parameters())
    shallow = make_encoder({"width": 32, "stem_stride": 1})
    deep = make_encoder({"width": 32, "stem_stride": 1, "blocks": "3,4,6,3"})
    assert shallow.state_dict().keys() == Encoder(32).state_dict().keys()
    assert [len(s) for s in deep.stages] == [3, 4, 6, 3]
    assert count(shallow) < 3e6 < count(deep) < 6e6 and deep(torch.zeros(2, 3, 96, 96)).shape == (2, 256)
