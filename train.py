"""Self-supervised training for the Image Challenge. Everything a run produces goes to runs/<name>/.

    python train.py --name r0                                    # develop: SimCLR, standard augmentation
    python train.py --name r3 --method vicreg --aug preserving   # the other corner of the 2x2
    python train.py --name final --full --readout multi --tta    # train on all images, for a submission

Labels are never used for training. Without --full, the ~750 labelled images are removed from the training set
and only the manifest development classes are scored, so the score is measured on images the encoder has not seen. With --full they are
trained on (without labels) and the score is optimistic. Scoring exports the encoder to ONNX and runs the
organisers' evaluate.py on it, exactly as for a submission.
"""

import argparse
import copy
import json
import math
import os
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.augment import PRESETS, MultiViews, make_transform
from src.losses import lejepa, nt_xent, vicreg
from src.models import READOUTS, TTA, make_encoder, Submission, projector
from src.official import evaluate, training_data
from src.submit import SIZE_CAP, per_class_accuracy, sha256, write_onnx


def score(encoder, path, data, readout, tta, power=1.0, fp16=False):
    # export moves its model to CPU, so it gets a copy
    write_onnx(Submission(copy.deepcopy(encoder), readout, tta, power), path, fp16)
    return evaluate(str(path), str(data))["score"]


def provenance():
    """Where and from which code a run was made, so any score can be traced back to both."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    if not commit and Path("REVISION").is_file():
        commit = Path("REVISION").read_text().strip()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    return {"commit": commit, "host": platform.node(), "torch": torch.__version__, "gpu": gpu}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run directory under runs/")
    p.add_argument("--resume", action="store_true", help="continue runs/<name>/checkpoint.pt")
    p.add_argument("--full", action="store_true", help="train on all images, including the labelled ones")
    p.add_argument("--data", default=None, help="train.parquet (default: challenge/data/, downloaded if missing)")
    p.add_argument("--method", choices=["simclr", "vicreg", "lejepa"], default="simclr")
    p.add_argument("--aug", choices=list(PRESETS), default="standard")
    p.add_argument("--rot90", action="store_true", help="add vertical flips and 90-degree rotations")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.2, help="SimCLR only")
    p.add_argument("--arch", choices=["resnet", "vit"], default="resnet")
    p.add_argument("--vit-dim", type=int, default=192, help="ViT: token width (192 with 12 blocks is ViT-Tiny, "
                                                            "5.4M parameters: it needs --fp16 to fit in 20 MiB)")
    p.add_argument("--vit-depth", type=int, default=12, help="ViT: number of blocks")
    p.add_argument("--vit-heads", type=int, default=3, help="ViT: attention heads")
    p.add_argument("--patch", type=int, default=8, help="ViT: patch size in pixels")
    p.add_argument("--drop-path", type=float, default=0.1, help="ViT: stochastic depth rate of the last block")
    p.add_argument("--views", type=int, default=2)
    p.add_argument("--proj-layers", type=int, default=2)
    p.add_argument("--stop-after", type=int, help="pause after this epoch without changing the cosine horizon")
    p.add_argument("--keep-epochs", type=int, nargs="+", default=[])
    p.add_argument("--width", type=int, default=32, help="stage widths are (w, 2w, 4w, 8w)")
    p.add_argument("--stem-stride", type=int, default=1, choices=[1, 2])
    p.add_argument("--proj-hidden", type=int, default=512)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--readout", default="last",
                   help="features exported to model.onnx: last, multi, or stage+pool tokens such as 2a,3a,4a,4m")
    p.add_argument("--tta", nargs="?", const="flip", default="none", choices=list(TTA),
                   help="average the exported features over test-time views (--tta alone means flip)")
    p.add_argument("--power", type=float, default=1.0, help="power normalisation of the exported features")
    p.add_argument("--fp16", action="store_true", help="store the exported weights in float16 (half the file size)")
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


def main():
    a = parse_args()
    run = Path("runs") / a.name
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".train.lock").open("a") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(a, run)


def train(a, run):
    end = a.epochs if a.stop_after is None else a.stop_after
    if not 1 <= end <= a.epochs or a.views < 2 or (a.method != "lejepa" and a.views != 2):
        raise ValueError("invalid stopping epoch or view count")
    ckpt_path, log_path, model = run / "checkpoint.pt", run / "log.jsonl", run / "model.onnx"
    if (log_path.exists() or ckpt_path.exists()) and not a.resume:
        raise SystemExit(f"{run} already holds a run. Pick another --name, or pass --resume to continue it.")

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    if a.resume:
        saved_args = json.loads((run / "config.json").read_text())
        for key, value in vars(a).items():
            if key in saved_args and key not in {"resume", "stop_after", "workers"} and saved_args[key] != value:
                raise ValueError(f"resume configuration differs for {key}")
    ds = training_data.load_training_data(a.data)
    labels = np.asarray(ds["label"])
    manifest = json.loads(Path("split_manifest.json").read_text())
    if sha256(a.data or training_data.DEFAULT_PATH) != manifest["data_sha256"]:
        raise ValueError("training data SHA-256 differs from split_manifest.json")
    train_idx = np.arange(len(ds)) if a.full else np.flatnonzero(labels == training_data.UNLABELLED)
    dev = np.flatnonzero(np.isin(labels, manifest["development_classes"]))
    if len(dev) != 513 or len(np.unique(labels[dev])) != 19:
        raise ValueError("expected 513 development images across 19 classes")
    eval_data = run / "holdout.parquet"
    ds.select(dev).to_parquet(str(eval_data))
    images = [im.convert("RGB") for im in ds.select(train_idx)["image"]]
    loader = DataLoader(MultiViews(images, make_transform(a.aug, a.rot90), a.views), a.batch_size, shuffle=True, drop_last=True,
                        num_workers=a.workers,
                        generator=torch.Generator().manual_seed(a.seed))

    encoder = make_encoder(vars(a)).to(device)
    head = projector(encoder.dim, a.proj_hidden, a.proj_dim, a.proj_layers).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    total, warmup = a.epochs * len(loader), a.warmup_epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = (lambda z1, z2: nt_xent(z1, z2, a.temperature)) if a.method == "simclr" else vicreg

    start = 1
    if a.resume:
        state = torch.load(ckpt_path, map_location=device)
        if state["epoch"] > end:
            raise ValueError("checkpoint already past requested stopping epoch")
        for obj, key in ((encoder, "encoder"), (head, "head"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        start = state["epoch"] + 1
        if log_path.exists():
            # Discard epochs newer than the last successful checkpoint on a timeout.
            rows = []
            for line in log_path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    break
                if record["epoch"] < start:
                    rows.append(line)
            log_path.with_suffix(".tmp").write_text("".join(line + "\n" for line in rows))
            log_path.with_suffix(".tmp").replace(log_path)
    else:
        (run / "config.json").write_text(json.dumps({**vars(a), **provenance()}, indent=1))
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"{device}: {len(images)} training images, {len(loader)} steps/epoch, encoder {n_params / 1e6:.2f}M "
          f"parameters, scoring on {eval_data}", flush=True)

    final = None
    if a.method == "lejepa" and start == 1:
        initial = score(encoder, run / "initial.onnx", eval_data, a.readout, a.tta, a.power, a.fp16)
        (run / "initial.json").write_text(json.dumps({"score": initial, "images": len(dev)}))
    for epoch in range(start, end + 1):
        torch.manual_seed(a.seed + epoch)
        loader.generator.manual_seed(a.seed + epoch)
        encoder.train()
        head.train()
        if amp:
            torch.cuda.reset_peak_memory_stats()
        t0, sums = time.time(), {}
        for views in loader:
            x = torch.cat(views).to(device, non_blocking=True)
            with torch.autocast("cuda" if amp else "cpu", enabled=amp):
                projections = head(encoder(x)).float().chunk(a.views)
            if a.method == "lejepa":
                z = torch.stack(projections, dim=1)
                loss, parts = lejepa(z, a.views)
                parts["projection_std"] = z.detach().std(dim=0).mean().item()
            else:
                loss, parts = loss_fn(*projections)
            if not torch.isfinite(loss):
                raise RuntimeError(f"loss is {loss.item()} at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in {"loss": loss.item(), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v
        row = {"epoch": epoch, **{k: round(v / len(loader), 4) for k, v in sums.items()},
               "seconds": round(time.time() - t0, 1)}
        if amp:
            row["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
        if epoch % a.eval_every == 0 or epoch == end or epoch in a.keep_epochs:
            row["score"] = final = round(score(encoder, model, eval_data, a.readout, a.tta, a.power, a.fp16), 4)
            if epoch in a.keep_epochs:
                by_class = per_class_accuracy(model, eval_data)
                domains = json.loads(Path("experiments/domains.json").read_text())
                row["per_class"] = by_class
                row["per_domain"] = {
                    domain: float(np.mean([acc for c, acc in by_class.items() if domains[str(c)] == domain]))
                    for domain in sorted({domains[str(c)] for c in by_class})
                }
            pending = run / "checkpoint.tmp"
            torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "args": vars(a)},
                       pending)
            if epoch in a.keep_epochs:
                snapshot = run / f"epoch-{epoch}"
                snapshot.mkdir(exist_ok=True)
                link = snapshot / "checkpoint.tmp"
                link.unlink(missing_ok=True)
                os.link(pending, link)
                link.replace(snapshot / "checkpoint.pt")
                (snapshot / "metrics.json").write_text(json.dumps(row, indent=2))
            pending.replace(ckpt_path)
        print(json.dumps(row), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    if end < a.epochs:
        return

    # Same weights, every export variant: a free ablation of the readout and the flip averaging.
    variants = {f"{r}{'+tta' if t == 'flip' else ''}": round(score(encoder, run / "variant.onnx", eval_data, r, t), 4)
                for r in READOUTS for t in ("none", "flip")}
    (run / "variant.onnx").unlink()
    if final is None:  # resumed after the last epoch
        final = round(score(encoder, model, eval_data, a.readout, a.tta, a.power, a.fp16), 4)
    size = model.stat().st_size
    (run / "results.json").write_text(json.dumps({
        "score": final, "full": a.full, "variants": variants, "onnx_bytes": size, "sha256": sha256(model),
        "per_class": per_class_accuracy(model, eval_data)}, indent=1))
    print(f"scores by export variant: {variants}")
    print(f"{model} ({a.readout}, tta {a.tta}): score {final}, {size / 2**20:.1f} MiB"
          + ("  OVER THE 20 MiB CAP" if size > SIZE_CAP else ""))


if __name__ == "__main__":
    main()
