"""Export trained runs to a submission file without retraining, and score it.

    python export.py runs/r0 --readout multi --tta flip --out submissions/r0_multi_flip.onnx
    python export.py runs/a runs/b --readout 2a,3a,4a --fp16 --out submissions/ab.onnx     # an ensemble
    python export.py runs/r0 --readout 2a,3a,4a,4s --tta flip --size 128 --out submissions/r0_128.onnx

A readout is last, multi, or stage+pool tokens (a = average, m = max, s = std), e.g. 2a,3a,4a,4m.
Writes <out>.json next to the model with how it was made, its score and its SHA-256.
"""

import argparse
import json
from pathlib import Path

import torch

from src.models import TTA, Encoder, Ensemble, Submission
from src.official import evaluate, training_data
from src.submit import SIZE_CAP, sha256, write_onnx


def load(run):
    state = torch.load(run / "checkpoint.pt", map_location="cpu")
    encoder = Encoder(state["args"]["width"], state["args"]["stem_stride"])
    encoder.load_state_dict(state["encoder"])
    return encoder, state


def scoring_data(run, cfg):
    return cfg["data"] or training_data.DEFAULT_PATH if cfg["full"] else run / "holdout.parquet"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+", help="run directories holding checkpoint.pt")
    p.add_argument("--readout", default="last")
    p.add_argument("--tta", default="none", choices=list(TTA))
    p.add_argument("--power", type=float, default=1.0)
    p.add_argument("--size", type=int, default=96, help="upscale the 96-pixel image to this size before the encoder")
    p.add_argument("--fp16", action="store_true", help="store weights in float16 (half the file size)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default=None, help="parquet to score on (default: the first run's scoring set)")
    a = p.parse_args()

    loaded = [load(run) for run in a.runs]
    members = [Submission(encoder, a.readout, a.tta, a.power, a.size) for encoder, _ in loaded]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    size = write_onnx(members[0] if len(members) == 1 else Ensemble(members), a.out, a.fp16)

    cfg = loaded[0][1]["args"]
    result = evaluate(str(a.out), str(a.data or scoring_data(a.runs[0], cfg)))
    record = {"runs": [str(r) for r in a.runs], "epochs": [s["epoch"] for _, s in loaded], "readout": a.readout,
              "tta": a.tta, "power": a.power, "size": a.size, "fp16": a.fp16, "score": round(result["score"], 4),
              "scored_on_seen_images": bool(cfg["full"]), "images": result["images"],
              "MiB": round(size / 2**20, 2), "sha256": sha256(a.out)}
    Path(f"{a.out}.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    if size > SIZE_CAP:
        print("OVER THE 20 MiB CAP")


if __name__ == "__main__":
    main()
