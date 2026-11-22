"""Exercise the production training entry point with a tiny CPU fixture and a probe spy."""
import json
import sys
from pathlib import Path

import numpy as np
from datasets import Dataset
from PIL import Image
import torch

import train
from export import load, scoring_data
from src.submit import sha256


def test_dev_only_staged_training(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "split_manifest.json").read_text())
    domains = (root / "experiments/domains.json").read_text()
    monkeypatch.chdir(tmp_path)
    Path("experiments").mkdir()
    Path("experiments/domains.json").write_text(domains)
    classes = manifest["development_classes"]
    labels = [-1, -1, manifest["locked_classes"][0]] + classes * 27
    imgs = [Image.new("RGB", (96, 96), (i % 255, 90, 70)) for i in range(len(labels))]
    Dataset.from_dict({"image": imgs, "label": labels}).to_parquet("train.parquet")
    manifest["data_sha256"] = sha256("train.parquet")
    Path("split_manifest.json").write_text(json.dumps(manifest))

    def probe(encoder, path, data, *options):
        saved = list(Dataset.from_parquet(str(data))["label"])
        assert len(saved) == 513 and set(saved) == set(classes)
        path.write_bytes(b"test model")
        return 0.5

    monkeypatch.setattr(train, "score", probe)
    monkeypatch.setattr(train, "per_class_accuracy", lambda *args: {c: 0.5 for c in classes})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    argv = ["train.py", "--name", "tiny", "--data", "train.parquet", "--arch", "vit",
            "--vit-depth", "4", "--vit-dim", "24", "--method", "lejepa", "--views", "4",
            "--proj-hidden", "32", "--proj-dim", "16", "--proj-layers", "3", "--epochs", "2",
            "--warmup-epochs", "1", "--keep-epochs", "1", "2", "--batch-size", "2", "--workers", "0"]
    monkeypatch.setattr(sys, "argv", argv + ["--stop-after", "1"])
    train.main()
    run = Path("runs/tiny")
    first = sha256(run / "epoch-1/checkpoint.pt")
    assert not (run / "results.json").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    train.main()
    assert first == sha256(run / "epoch-1/checkpoint.pt")
    encoder, state = load(run / "epoch-2")
    assert state["epoch"] == 2 and state["sched"]["last_epoch"] == 2
    assert scoring_data(run / "epoch-2", state["args"]) == run / "holdout.parquet"
    metrics = json.loads((run / "epoch-2/metrics.json").read_text())
    assert metrics["projection_std"] > 0 and np.isfinite(metrics["loss"])
    assert len(metrics["per_domain"]) == 3
    assert encoder.dim == 24 and (run / "results.json").exists()
