"""Self-supervised training for the Image Challenge. Everything a run produces goes to runs/<name>/.

    python train.py --name r0                                    # develop: SimCLR, standard augmentation
    python train.py --name r3 --method vicreg --aug preserving   # the other corner of the 2x2
    python train.py --name lj --method lejepa --views 4 --aug strong --lr 1e-3 --weight-decay 0.05 \
                    --proj-layers 3 --proj-hidden 2048 --proj-dim 16      # LeJEPA as in its authors' example
    python train.py --name vit --arch vit --method lejepa --views 4 --aug strong --batch-size 256 --lr 2e-3 \
                    --weight-decay 0.05 --proj-layers 3 --proj-hidden 2048 --proj-dim 16 --epochs 800 --fp16
                                                                 # the authors' encoder too: a ViT with 8-pixel patches
    python train.py --name final --full --readout multi --tta    # train on all images, for a submission

Labels are never used for training. Without --full, the ~750 labelled images are removed from the training set
and only used for scoring, so the score is measured on images the encoder has not seen. With --full they are
trained on (without labels) and the score is optimistic. Scoring exports the encoder to ONNX and runs the
organisers' evaluate.py on it, exactly as for a submission.
"""

import argparse
import copy
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.augment import GLOBAL_SCALE, LOCAL_SCALE, LOCAL_SIZE, PRESETS, Degrade, Views, make_transform
from src.losses import lejepa, nt_xent, vicreg
from src.models import READOUTS, TTA, Submission, make_encoder, projector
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
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    return {"commit": commit, "host": platform.node(), "torch": torch.__version__, "gpu": gpu}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run directory under runs/")
    p.add_argument("--resume", action="store_true", help="continue runs/<name>/checkpoint.pt")
    p.add_argument("--full", action="store_true", help="train on all images, including the labelled ones")
    p.add_argument("--exclude-domain", choices=["galaxy", "natural", "satellite"],
                   help="leave this domain out of training, so its score measures transfer to unseen classes "
                        "(domains from experiments/image_domains.txt, see scripts/predict_domains.py)")
    p.add_argument("--data", default=None, help="train.parquet (default: challenge/data/, downloaded if missing)")
    p.add_argument("--method", choices=["simclr", "vicreg", "lejepa"], default="simclr")
    p.add_argument("--views", type=int, default=2, help="full-size views per image (LeJEPA takes any number)")
    p.add_argument("--local-views", type=int, default=0,
                   help="multi-crop, LeJEPA only: extra 48-pixel views of small crops; full-size crops then cover 30-100%%")
    p.add_argument("--local-scale", default=",".join(map(str, LOCAL_SCALE)),
                   help="multi-crop: smallest and largest share of the image a local view covers")
    p.add_argument("--lam", type=float, default=0.02, help="LeJEPA only: weight of SIGReg against the prediction loss")
    p.add_argument("--aug", choices=list(PRESETS), default="standard")
    p.add_argument("--rot90", action="store_true", help="add vertical flips and 90-degree rotations")
    p.add_argument("--degrade", type=float, default=0.0,
                   help="chance that a view is degraded in one of the --degrade-kinds ways (0.3 is a good value)")
    p.add_argument("--degrade-kinds", default=",".join(Degrade.DEFAULT_KINDS),
                   help=f"comma-separated, from {','.join(Degrade.RANGES)}")
    p.add_argument("--degrade-max", type=float, default=1.0,
                   help="widen every degradation range at its severe end by this factor (1.5: noise sigma up to 0.15)")
    p.add_argument("--mask", type=float, default=0.0,
                   help="chance that a full-size view has 10-40%% of its area blanked out in square cells")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.2, help="SimCLR only")
    p.add_argument("--arch", choices=["resnet", "vit"], default="resnet")
    p.add_argument("--width", type=int, default=32, help="ResNet: stage widths are (w, 2w, 4w, 8w)")
    p.add_argument("--blocks", default="2,2,2,2",
                   help="ResNet: residual blocks per stage; 3,4,6,3 is the ResNet-34 layout (needs --fp16 to fit 20 MiB)")
    p.add_argument("--stem-stride", type=int, default=1, choices=[1, 2], help="ResNet only")
    p.add_argument("--vit-dim", type=int, default=192, help="ViT: token width (192 with 12 blocks is ViT-Tiny, "
                                                            "5.4M parameters: it needs --fp16 to fit in 20 MiB)")
    p.add_argument("--vit-depth", type=int, default=12, help="ViT: number of blocks")
    p.add_argument("--vit-heads", type=int, default=3, help="ViT: attention heads")
    p.add_argument("--patch", type=int, default=8, help="ViT: patch size in pixels")
    p.add_argument("--drop-path", type=float, default=0.1, help="ViT: stochastic depth rate of the last block")
    p.add_argument("--proj-hidden", type=int, default=512)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--proj-layers", type=int, default=2, help="linear layers in the projector")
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
    if a.full and a.exclude_domain:
        raise SystemExit("--exclude-domain is a validation mode; it makes no sense together with --full")
    if a.method != "lejepa" and (a.views, a.local_views) != (2, 0):
        raise SystemExit(f"{a.method} is defined on two full-size views; --views and --local-views are for lejepa")
    run = Path("runs") / a.name
    ckpt_path, log_path, model = run / "checkpoint.pt", run / "log.jsonl", run / "model.onnx"
    if log_path.exists() and not a.resume:
        raise SystemExit(f"{run} already holds a run. Pick another --name, or pass --resume to continue it.")
    run.mkdir(parents=True, exist_ok=True)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    ds = training_data.load_training_data(a.data)
    labels = np.asarray(ds["label"])
    if a.full:
        train_idx = np.arange(len(ds))
        eval_data = a.data or training_data.DEFAULT_PATH
    else:
        train_idx = np.flatnonzero(labels == training_data.UNLABELLED)
        eval_data = run / "holdout.parquet"
        ds.select(np.flatnonzero(labels != training_data.UNLABELLED)).to_parquet(str(eval_data))
    if a.exclude_domain:
        domain = Path("experiments/image_domains.txt").read_text().strip()  # one letter per image
        assert len(domain) == len(ds), "experiments/image_domains.txt does not match the training data"
        train_idx = train_idx[[domain[i] != a.exclude_domain[0] for i in train_idx]]
    images = [im.convert("RGB") for im in ds.select(train_idx)["image"]]
    full_scale = GLOBAL_SCALE if a.local_views else None
    degrade = Degrade(a.degrade, a.degrade_kinds.split(","), a.degrade_max) if a.degrade else None
    groups = [(make_transform(a.aug, a.rot90, scale=full_scale, degrade=degrade, mask=a.mask), a.views)]
    if a.local_views:
        local_scale = tuple(float(v) for v in a.local_scale.split(","))
        groups.append((make_transform(a.aug, a.rot90, LOCAL_SIZE, local_scale, degrade), a.local_views))
    loader = DataLoader(Views(images, groups), a.batch_size, shuffle=True, drop_last=True,
                        num_workers=a.workers, persistent_workers=a.workers > 0,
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
    loss_fn = {"simclr": lambda z: nt_xent(z[:, 0], z[:, 1], a.temperature), "vicreg": lambda z: vicreg(z[:, 0], z[:, 1]),
               "lejepa": lambda z: lejepa(z, a.views, a.lam)}[a.method]

    start = 1
    if a.resume:
        state = torch.load(ckpt_path, map_location=device)
        for obj, key in ((encoder, "encoder"), (head, "head"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            obj.load_state_dict(state[key])
        start = state["epoch"] + 1
    else:
        (run / "config.json").write_text(json.dumps({**vars(a), **provenance()}, indent=1))
    n_params = sum(p.numel() for p in encoder.parameters())
    print(f"{device}: {len(images)} training images, {len(loader)} steps/epoch, encoder {n_params / 1e6:.2f}M "
          f"parameters, scoring on {eval_data}", flush=True)

    final = None
    for epoch in range(start, a.epochs + 1):
        encoder.train()
        head.train()
        t0, sums = time.time(), {}
        for batch in loader:  # one stack [B, views, 3, H, W] per view size
            with torch.autocast("cuda" if amp else "cpu", enabled=amp):
                z = torch.cat([head(encoder(x.to(device, non_blocking=True).flatten(0, 1))).unflatten(0, x.shape[:2])
                               for x in batch], 1)
            loss, parts = loss_fn(z.float())  # [B, views, D]; the loss itself always runs in float32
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
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            row["score"] = final = round(score(encoder, model, eval_data, a.readout, a.tta, a.power, a.fp16), 4)
            torch.save({"encoder": encoder.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "args": vars(a)},
                       ckpt_path)
        print(json.dumps(row), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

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
