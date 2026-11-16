"""Re-export a trained run with a different readout, without retraining, and score it.

    python export.py runs/r0 --readout multi --tta --out submissions/r0_multi_tta.onnx
"""

import argparse
import json
from pathlib import Path

import torch

from src.models import Encoder, Submission
from src.official import evaluate, export_onnx, training_data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="run directory holding checkpoint.pt")
    p.add_argument("--readout", choices=["last", "multi"], default="last")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default=None, help="parquet to score on (default: the run's own scoring set)")
    a = p.parse_args()

    state = torch.load(a.run / "checkpoint.pt", map_location="cpu")
    cfg = state["args"]
    encoder = Encoder(cfg["width"], cfg["stem_stride"])
    encoder.load_state_dict(state["encoder"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(Submission(encoder, a.readout, a.tta), str(a.out))

    data = a.data or (cfg["data"] or training_data.DEFAULT_PATH if cfg["full"] else a.run / "holdout.parquet")
    result = evaluate(str(a.out), str(data))
    print(json.dumps({"epoch": state["epoch"], "score": result["score"], "images": result["images"],
                      "MiB": round(a.out.stat().st_size / 2**20, 1)}))


if __name__ == "__main__":
    main()
