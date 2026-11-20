import numpy as np
import onnxruntime as ort
import pytest
import torch

from src.models import Encoder, Ensemble, Submission, make_encoder
from src.submit import SIZE_CAP, write_onnx
from src.vit import ViT, positions


def test_vit_has_the_encoder_interface():
    vit = ViT(dim=64, depth=4, heads=2).eval()
    x = torch.randn(2, 3, 96, 96)
    maps = vit.maps(x)
    assert [tuple(m.shape) for m in maps] == [(2, 64, 12, 12)] * 4 and vit.dim == 64
    assert torch.allclose(vit(x), maps[-1].mean((2, 3)))


def test_training_and_exported_attention_agree():
    torch.manual_seed(0)
    vit, x = ViT(dim=64, depth=4, heads=2, drop_path=0.0), torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(vit.train()(x), vit.eval()(x), atol=1e-5)


def test_positions_of_a_larger_grid_stay_in_the_training_range():
    small, large = positions(12, 12, 64, 12, "cpu"), positions(18, 18, 64, 12, "cpu")
    assert small.shape == (144, 64) and large.shape == (324, 64)
    assert len(torch.unique(small.round(decimals=4), dim=0)) == 144  # every patch has its own code
    assert torch.allclose(positions(24, 24, 64, 12, "cpu").unflatten(0, (24, 24))[:2, :2].mean((0, 1)),
                          small.unflatten(0, (12, 12))[0, 0], atol=0.05)  # the same place gets nearly the same code


@pytest.mark.parametrize("readout,tta,size", [("last", "none", 96), ("2a,3a,4a,4s", "flip", 96), ("multi", "flip", 144)])
def test_vit_export_meets_the_submission_format(tmp_path, readout, tta, size):
    path = tmp_path / "model.onnx"
    write_onnx(Submission(ViT(dim=64, depth=4, heads=2), readout, tta, size=size), path, fp16=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        out = session.run(None, {"image": np.random.randn(batch, 3, 96, 96).astype(np.float32)})[0]
        assert out.shape == (batch, 1024) and out.dtype == np.float32 and np.isfinite(out).all()


def test_vit_tiny_fits_the_size_cap_only_in_fp16(tmp_path):
    vit = ViT()  # the default: 192 wide, 12 blocks
    assert 5.0e6 < sum(p.numel() for p in vit.parameters()) < 5.6e6
    assert write_onnx(Submission(vit), tmp_path / "half.onnx", fp16=True) < 0.6 * SIZE_CAP


def test_a_resnet_and_a_vit_export_as_one_ensemble(tmp_path):
    members = [Submission(Encoder(width=8, stem_stride=2), "4a,4s", "flip"), Submission(ViT(64, 4, 2), "4a,4s", "flip")]
    write_onnx(Ensemble(members), tmp_path / "both.onnx", fp16=True)
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert Ensemble(members).eval()(x).shape == (2, 2 * 64 + 2 * 64)


def test_runs_from_before_the_arch_option_are_resnets():
    assert isinstance(make_encoder({"width": 32, "stem_stride": 1}), Encoder)
    vit = make_encoder({"arch": "vit", "vit_dim": 64, "vit_depth": 4, "vit_heads": 2, "patch": 8, "drop_path": 0.1})
    assert isinstance(vit, ViT)
