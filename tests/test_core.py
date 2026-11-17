import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn.functional as F

from src.augment import PRESETS, make_transform
from src.losses import nt_xent, vicreg
from src.models import Encoder, Ensemble, Submission, view
from src.submit import write_onnx


def test_nt_xent_matches_a_direct_computation():
    torch.manual_seed(0)
    z1, z2 = torch.randn(3, 8), torch.randn(3, 8)
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = (z @ z.T / 0.2).tolist()
    positive = [3, 4, 5, 0, 1, 2]
    expected = 0.0
    for i in range(6):
        others = [np.exp(sim[i][j]) for j in range(6) if j != i]
        expected -= np.log(np.exp(sim[i][positive[i]]) / sum(others)) / 6
    assert nt_xent(z1, z2, 0.2)[0].item() == pytest.approx(expected, rel=1e-5)


def test_nt_xent_prefers_aligned_views():
    torch.manual_seed(0)
    z = torch.randn(16, 32)
    assert nt_xent(z, z + 0.01 * torch.randn_like(z))[0] < nt_xent(z, torch.randn_like(z))[0]


def test_vicreg_terms():
    torch.manual_seed(0)
    z = torch.randn(256, 16)
    _, parts = vicreg(z, z)
    assert parts["inv"] == 0 and parts["var"] < 0.1 and parts["cov"] < 0.5
    _, collapsed = vicreg(torch.zeros(256, 16), torch.zeros(256, 16))
    assert collapsed["var"] == pytest.approx(0.99, abs=1e-3)  # every dimension has std ~0, far below the hinge at 1


@pytest.mark.parametrize("loss_fn", [nt_xent, vicreg])
def test_losses_give_the_encoder_gradients(loss_fn):
    torch.manual_seed(0)
    encoder = Encoder(width=8, stem_stride=2)
    z1, z2 = encoder(torch.randn(8, 3, 96, 96)).chunk(2)
    loss, _ = loss_fn(z1, z2)
    loss.backward()
    assert torch.isfinite(loss) and encoder.stem[0].weight.grad.abs().sum() > 0


def test_readouts_select_stages_and_pooling():
    encoder = Encoder(width=8, stem_stride=2)
    x = torch.randn(2, 3, 96, 96)
    assert encoder(x).shape == (2, 64)
    assert Submission(encoder, "last")(x).shape == (2, 64)
    assert Submission(encoder, "multi")(x).shape == (2, 16 + 32 + 64)
    assert Submission(encoder, "1a,4a,4m,4s")(x).shape == (2, 8 + 3 * 64)
    assert torch.equal(Submission(encoder.eval(), "last")(x), encoder(x))


def test_the_eight_views_are_distinct_symmetries():
    x = torch.randn(1, 3, 96, 96)
    views = [view(x, i) for i in range(8)]
    assert all(v.shape == x.shape for v in views) and torch.equal(views[0], x) and torch.equal(views[4], x.flip(3))
    assert all(not torch.equal(views[i], views[j]) for i in range(8) for j in range(i))
    assert all(torch.allclose(v.sum(), x.sum(), rtol=1e-4) for v in views)


@pytest.mark.parametrize("preset", list(PRESETS))
def test_transforms_give_normalised_96x96_tensors(preset):
    from PIL import Image

    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 96, 3), dtype=np.uint8))
    x = make_transform(preset, rot90=True)(image)
    assert x.shape == (3, 96, 96) and x.dtype == torch.float32 and x.min() < 0


@pytest.mark.parametrize("readout,tta,power,fp16", [("last", "none", 1.0, False), ("2a,3a,4a,4m,4s", "d4", 0.5, True)])
def test_export_meets_the_submission_format(tmp_path, readout, tta, power, fp16):
    path = tmp_path / "model.onnx"
    write_onnx(Submission(Encoder(width=8, stem_stride=2), readout, tta, power), path, fp16)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [i.name for i in session.get_inputs()] == ["image"]
    for batch in (1, 3):
        out = session.run(None, {"image": np.random.randn(batch, 3, 96, 96).astype(np.float32)})[0]
        assert out.shape == (batch, 1024) and out.dtype == np.float32 and np.isfinite(out).all()


def test_fp16_storage_halves_the_file_and_keeps_the_embedding(tmp_path):
    torch.manual_seed(0)
    model = Submission(Encoder(width=16, stem_stride=2), "multi").eval()
    x = torch.randn(4, 3, 96, 96)
    full = write_onnx(model, tmp_path / "full.onnx")
    half = write_onnx(model, tmp_path / "half.onnx", fp16=True)
    assert half < 0.55 * full
    run = lambda p: ort.InferenceSession(str(tmp_path / p), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    a, b = run("full.onnx"), run("half.onnx")
    assert np.abs(a - b).max() < 1e-2 * np.abs(a).max()


def test_an_ensemble_concatenates_its_members():
    x = torch.randn(2, 3, 96, 96)
    a, b = Submission(Encoder(width=8, stem_stride=2)), Submission(Encoder(width=8, stem_stride=2), "multi")
    assert torch.equal(Ensemble([a, b])(x), torch.cat([a(x), b(x)], 1))


def test_flip_plus_d4_concatenates_the_two_averages():
    encoder = Encoder(width=8, stem_stride=2).eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        both, flip, d4 = (Submission(encoder, "multi", t)(x) for t in ("flip+d4", "flip", "d4"))
    assert torch.equal(both, torch.cat([flip, d4], 1))


@pytest.mark.parametrize("tta", ["flip", "d4"])
def test_view_averaging_makes_the_embedding_invariant(tta):
    model = Submission(Encoder(width=8, stem_stride=2), "multi", tta).eval()
    x = torch.randn(2, 3, 96, 96)
    with torch.no_grad():
        assert torch.allclose(model(x), model(x.flip(3)), atol=1e-5)
        if tta == "d4":
            assert torch.allclose(model(x), model(x.transpose(2, 3)), atol=1e-5)
