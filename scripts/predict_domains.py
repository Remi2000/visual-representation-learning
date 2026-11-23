"""Predict the domain (galaxy, natural, satellite) of every training image, for leave-one-domain-out validation.

    python scripts/predict_domains.py runs/r0_e800

The leaderboard scores classes the encoder never saw in training, which the held-out score cannot imitate: its
images are new, their classes are not. `train.py --exclude-domain galaxy` leaves a whole domain out of training
instead, so that domain's labelled images measure transfer to unseen classes. Most images carry no label, so
their domain is predicted here: a ridge probe on a trained encoder's features, fit on the labelled images with
their domain (experiments/domains.json) as the target. Labels only shape this validation split; they still never
reach a training objective.

Writes experiments/image_domains.txt: one letter (g, n or s) per row of train.parquet.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from export import load  # noqa: E402
from src.models import pooled  # noqa: E402
from src.official import MEAN, STD, Ridge, training_data  # noqa: E402

OUT = Path("experiments/image_domains.txt")


@torch.no_grad()
def main():
    encoder, state = load(Path(sys.argv[1]))
    encoder.eval()
    ds = training_data.load_training_data(state["args"]["data"])
    labels = np.asarray(ds["label"])
    feats = []
    for start in range(0, len(ds), 100):
        x = np.stack([np.asarray(im.convert("RGB"), dtype=np.float32) for im in ds[start:start + 100]["image"]]) / 255.0
        x = torch.from_numpy(((x - MEAN) / STD).astype(np.float32).transpose(0, 3, 1, 2))
        feats.append(pooled(encoder.maps(x), "2a,3a,4a").numpy())
    feats = np.concatenate(feats)

    domains = json.loads(Path("experiments/domains.json").read_text())
    known = np.flatnonzero([str(c) in domains for c in labels])
    target = np.array([domains[str(labels[i])][0] for i in known])
    probe = Ridge().fit(feats[known], target)
    print(f"leave-one-out accuracy of the domain probe on {len(known)} labelled images: {(probe.loo_pred == target).mean():.4f}")
    letters = probe.predict(feats)
    letters[known] = target
    OUT.write_text("".join(letters) + "\n")
    print(f"{OUT}: " + ", ".join(f"{(letters == d).sum()} {d}" for d in "gns"))


if __name__ == "__main__":
    main()
