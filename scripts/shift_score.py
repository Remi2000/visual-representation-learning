"""Score exported models on clean and on degraded copies of the labelled images.

    python scripts/shift_score.py runs/r0/model.onnx submissions/a.onnx [--data runs/r0/holdout.parquet]

Two reasons for a second score next to the one train.py prints.

Per domain and few-shot. A pre-release version of the organisers' evaluator, as read by another team in this
course (github.com/DarkPalad1n/stable-challenge-image, challenge_score.py), averaged two parts over the three
domains: a probe fit and tested inside each domain, and a probe fit on 10 images per class. The score here mirrors
that: the mean of the leave-one-out accuracy per domain and of the 10-shot accuracy per domain. It differs from
the leaderboard, which uses other images and, for the few-shot part, classes that were not in the training data.

Degraded images. That evaluator also had evaluation splits of degraded images, and that team's upload trained on
degraded crops gained on the leaderboard at an unchanged clean score. So every model is also scored on seven
degraded copies (their choice of degradations, kept for comparison); "shift" is the mean over the seven.

--extra scores eight other copies instead, to see what the seven miss: a harder step of each kind (noise.15,
blur3, low24, jpeg10) and four other kinds (salt-and-pepper noise, pixelation, motion blur, low contrast).
train.py --degrade-kinds can train on salt-and-pepper noise; "pixel32", "motion5" and "contr.4" are in no
training option, so they stay unseen for every model. "extra" is the mean over the eight.

Labels are used here only, for scoring. --data defaults to holdout.parquet next to each model.
"""

import argparse
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from datasets import Dataset
from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.official import Ridge, embed  # noqa: E402

DOMAINS = Path(__file__).resolve().parents[1] / "experiments" / "domains.json"
SHOTS, EPISODES = 10, 20


def noise(sigma):
    def shift(image, rng):
        pixels = np.asarray(image, np.float32) / 255 + rng.normal(0, sigma, (*image.size[::-1], 3))
        return Image.fromarray((np.clip(pixels, 0, 1) * 255).round().astype(np.uint8))
    return shift


def low_resolution(side):
    return lambda image, rng: image.resize((side, side), Image.BILINEAR).resize(image.size, Image.BILINEAR)


def jpeg(quality):
    def shift(image, rng):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality)
        return Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return shift


def impulse(fraction):
    def shift(image, rng):
        pixels, draw = np.array(image), rng.random((*image.size[::-1], 3))
        pixels[draw < fraction / 2], pixels[draw > 1 - fraction / 2] = 0, 255
        return Image.fromarray(pixels)
    return shift


SHIFTS = {
    "clean": lambda image, rng: image,
    "noise.05": noise(0.05),
    "noise.10": noise(0.10),
    "blur1": lambda image, rng: image.filter(ImageFilter.GaussianBlur(1)),
    "blur2": lambda image, rng: image.filter(ImageFilter.GaussianBlur(2)),
    "low48": low_resolution(48),
    "low32": low_resolution(32),
    "jpeg20": jpeg(20),
}
EXTRA = {
    "clean": SHIFTS["clean"],
    "noise.15": noise(0.15),
    "blur3": lambda image, rng: image.filter(ImageFilter.GaussianBlur(3)),
    "low24": low_resolution(24),
    "jpeg10": jpeg(10),
    "imp.05": impulse(0.05),
    "pixel32": lambda image, rng: image.resize((32, 32), Image.BOX).resize(image.size, Image.NEAREST),
    "motion5": lambda image, rng: image.filter(ImageFilter.Kernel((5, 5), [0] * 10 + [1] * 5 + [0] * 10)),  # horizontal
    "contr.4": lambda image, rng: ImageEnhance.Contrast(image).enhance(0.4),
}


def score(z, y, domain):
    """Mean of the in-domain and the few-shot accuracy, each averaged over the domains. The episodes are seeded, so
    every model and every copy is scored on the same splits."""
    rng, in_domain, few_shot = np.random.default_rng(0), [], []
    for d in sorted(set(domain)):
        zd, yd = z[domain == d], y[domain == d]
        in_domain.append((Ridge().fit(zd, yd).loo_pred == yd).mean())
        accuracies = []
        for _ in range(EPISODES):
            support = np.concatenate([rng.permutation(np.flatnonzero(yd == c))[:SHOTS] for c in np.unique(yd)])
            query = np.setdiff1d(np.arange(len(yd)), support)
            accuracies.append((Ridge().fit(zd[support], yd[support]).predict(zd[query]) == yd[query]).mean())
        few_shot.append(np.mean(accuracies))
    return float((np.mean(in_domain) + np.mean(few_shot)) / 2)


def shift_scores(model, data, shifts=SHIFTS):
    ds = Dataset.from_parquet(str(data))
    ds = ds.select(np.flatnonzero(np.asarray(ds["label"]) != -1))
    images, y = [image.convert("RGB") for image in ds["image"]], np.asarray(ds["label"])
    domain_of = json.loads(DOMAINS.read_text())
    domain = np.array([domain_of[str(c)] for c in y])
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(8, len(os.sched_getaffinity(0)))  # the CPUs this job may use
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    out = {}
    for name, shift in shifts.items():
        rng = np.random.default_rng(0)
        z = embed(session, {"image": [shift(image, rng) for image in images]})
        if name == "clean":
            out["loo"] = float((Ridge().fit(z, y).loo_pred == y).mean())  # the score train.py prints
        out[name] = score(z, y, domain)
    out["shift"] = float(np.mean([out[name] for name in shifts if name != "clean"]))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+", help="ONNX files")
    p.add_argument("--data", default=None, help="parquet with image and label columns")
    p.add_argument("--extra", action="store_true", help="score the eight extra degradations instead of the seven")
    a = p.parse_args()
    shifts = EXTRA if a.extra else SHIFTS
    columns = ["loo", *shifts, "shift"]
    print("model".ljust(44) + "".join(c.rjust(9) for c in ["loo", *shifts, "extra" if a.extra else "shift"]))
    for model in a.models:
        data = a.data or Path(model).parent / "holdout.parquet"
        if not Path(data).is_file():
            raise SystemExit(f"{data} not found: pass --data with the labelled images this model has not trained on")
        result = shift_scores(model, data, shifts)
        print(str(model)[-43:].ljust(44) + "".join(f"{result[c]:9.4f}" for c in columns), flush=True)
