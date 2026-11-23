"""Score many export variants of trained runs at once, without retraining and without exporting.

    python scripts/sweep_export.py runs/r0 runs/r0_s29 runs/r0_s43

Each run's scoring images pass through its encoder once per test-time view. Every variant (which stages, which
pooling, which views, power normalisation) is then assembled from those pooled features and scored with the
organisers' probe. With several runs the table is sorted by the mean over runs, which is what to trust: one run's
750 images move by a point or two from noise alone. Pass runs trained in the same mode (all held-out, or all --full).

With --ensemble, the runs' features are also concatenated and scored as one model (needs --fp16 at export to fit
several encoders in 20 MiB). With experiments/domains.json present, each variant's accuracy is also given per domain
(the mean over the domain's classes, averaged over runs), which shows where a variant gains or loses.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export import load, scoring_data  # noqa: E402
from src.models import POOLS, TTA, view  # noqa: E402
from src.official import MEAN, STD, Ridge  # noqa: E402

READOUTS = ["4a", "3a,4a", "2a,3a,4a", "1a,2a,3a,4a", "4a,4m", "3a,4a,4m", "2a,3a,4a,4m", "3a,4a,3m,4m",
            "2a,3a,4a,3m,4m", "2a,3a,4a,2m,3m,4m", "1a,2a,3a,4a,1m,2m,3m,4m", "4a,4s", "2a,3a,4a,4s",
            "2a,3a,4a,2s,3s,4s", "2a,3a,4a,4m,4s"]
POWERS = [1.0, 0.5]
REFERENCE = ("4a", "none", 1.0)
DOMAINS = Path("experiments/domains.json")


@torch.no_grad()
def pooled_features(run, device):
    """{token: array [8 views, images, channels]} and the labels of the run's scoring images."""
    encoder, state = load(run)
    encoder = encoder.to(device).eval()
    ds = Dataset.from_parquet(str(scoring_data(run, state["args"])))
    ds = ds.select(np.flatnonzero(np.asarray(ds["label"]) != -1))
    x = np.stack([np.asarray(im, dtype=np.float32) for im in ds["image"]]) / 255.0  # as the evaluator does
    x = torch.from_numpy(((x - MEAN) / STD).astype(np.float32).transpose(0, 3, 1, 2))
    feats = {f"{s}{p}": [[] for _ in range(8)] for s in "1234" for p in POOLS}
    for batch in x.split(128):
        for i in range(8):
            maps = encoder.maps(view(batch.to(device), i))
            for token, views in feats.items():
                views[i].append(POOLS[token[1]](maps[int(token[0]) - 1]).cpu().numpy())
    return {t: np.stack([np.concatenate(v) for v in views]) for t, views in feats.items()}, np.asarray(ds["label"])


def assemble(feats, readout, tta, power):
    z = np.concatenate([feats[t][group].mean(0) for group in TTA[tta] for t in readout.split(",")], 1)
    return z if power == 1 else np.clip(z, 0, None) ** power


def correct(z, y):
    """Per image: does the official probe, fit without that image, predict its class?"""
    return Ridge().fit(z.astype(np.float32), y).loo_pred == y


def by_domain(hit, y, domains):
    """Mean per-class accuracy within each domain, as scripts/summarize.py reports it."""
    names = sorted(set(domains.values()))
    return {n: float(np.mean([hit[y == c].mean() for c in np.unique(y) if domains.get(str(c)) == n])) for n in names}


def cell(row, column):
    v = row[column]
    if v is None:
        return ""
    if column == "delta":
        return f"{v:+.4f}"
    if column == "power":
        return f"{v:g}"
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--ensemble", action="store_true", help="also score the runs' features concatenated")
    p.add_argument("--top", type=int, default=20, help="rows to print")
    p.add_argument("--csv", type=Path, default=Path("experiments/export_sweep.csv"))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = [pooled_features(run, device) for run in a.runs]
    labels = data[0][1]
    if a.ensemble:
        assert all(np.array_equal(y, labels) for _, y in data), "runs are scored on different images"

    domains = json.loads(DOMAINS.read_text()) if DOMAINS.exists() else {}
    rows = []
    for readout in READOUTS:
        for tta in TTA:
            dims = [assemble(f, readout, tta, 1.0).shape[1] for f, _ in data]
            if max(dims) > 1024:
                continue
            for power in POWERS:
                zs = [assemble(f, readout, tta, power) for f, _ in data]
                hits = [correct(z, y) for z, (_, y) in zip(zs, data)]
                split = [by_domain(hit, y, domains) for hit, (_, y) in zip(hits, data)]
                row = {"readout": readout, "dims": dims[0], "tta": tta, "power": power,
                       "mean": float(np.mean([hit.mean() for hit in hits])),
                       **{name: float(np.mean([d[name] for d in split])) for name in split[0]},
                       **{run.name: float(hit.mean()) for run, hit in zip(a.runs, hits)}}
                if a.ensemble:
                    row["ensemble"] = float(correct(np.concatenate(zs, 1), labels).mean()) if sum(dims) <= 1024 else None
                rows.append(row)

    reference = next(r["mean"] for r in rows if (r["readout"], r["tta"], r["power"]) == REFERENCE)
    for r in rows:
        r["delta"] = r["mean"] - reference
    rows.sort(key=lambda r: -r["mean"])

    columns = ["readout", "dims", "tta", "power", "mean", "delta", *sorted(set(domains.values()))]
    columns += [run.name for run in a.runs]
    columns += ["ensemble"] if a.ensemble else []
    shown = rows[: a.top] + [r for r in rows[a.top:] if (r["readout"], r["tta"], r["power"]) == REFERENCE]
    widths = {c: max(len(c), *(len(cell(r, c)) for r in shown)) for c in columns}
    print("  ".join(c.ljust(widths[c]) for c in columns))
    for r in shown:
        print("  ".join(cell(r, c).ljust(widths[c]) for c in columns))
    print(f"\ndelta is against {REFERENCE} = {reference:.4f}; {len(labels)} images per run")

    a.csv.parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows({c: (round(r[c], 4) if isinstance(r[c], float) else r[c]) for c in columns} for r in rows)
    print(f"all {len(rows)} variants: {a.csv}")


if __name__ == "__main__":
    main()
