# Visual Representation Learning

Lightweight self-supervised image encoders for the CSCI 2952X
[Image Challenge](https://github.com/galilai-group/stable-challenge-image): train an encoder without labels on
7,500 images (96x96, three domains), export it to a single ONNX file of at most 20 MiB, and get scored by a linear
probe on held-out images of new classes.

## Setup

```bash
git clone --recurse-submodules https://github.com/WesleyJunweiSu/visual-representation-learning.git
cd visual-representation-learning
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
uv run pytest -q
```

The organisers' repository is the `challenge/` submodule, pinned to a commit and used unmodified for data
loading, ONNX export and scoring. If `challenge/` is empty, run `git submodule update --init`.

**Windows with an NVIDIA GPU:** the default PyTorch wheel on Windows is CPU-only, so the check above prints
`False`. Install the CUDA build that https://pytorch.org/get-started/locally/ lists for your driver, for example
`uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/<cuXXX>`, and from then
on start scripts with `uv run --no-sync` so uv does not swap the CPU build back in.

**Oscar:** its NVIDIA driver supports CUDA 12.9, older than the CUDA build of the default Linux wheel. Once,
after `uv sync`: `uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128`
(or `cu126`), then start scripts with `uv run --no-sync`, as `scripts/train.sbatch` does.

The training data (122 MB) is downloaded to `challenge/data/train.parquet` on the first run.

## Training

```bash
uv run train.py --name smoke --epochs 2 --eval-every 1           # 1. does it run, and how long is an epoch?
uv run train.py --name r0                                         # 2. baseline: SimCLR, standard augmentation
uv run train.py --name r1 --method vicreg
uv run train.py --name r2 --aug preserving
uv run train.py --name r3 --method vicreg --aug preserving
```

Each run writes to `runs/<name>/`: `config.json`, `log.jsonl` (loss per epoch, score every `--eval-every`
epochs), `checkpoint.pt`, `model.onnx`, and `results.json` with the score of every export variant
(`last`/`multi` readout, with and without flip averaging) from the same weights. An interrupted run continues
with the same command plus `--resume`. On Oscar: `sbatch scripts/train.sbatch --name r0`.

Without `--full`, the ~750 labelled images are held out of training and used only for scoring, so scores are
measured on unseen images and comparable across runs. Labels never enter the training objective.

| Option | Default | Notes |
|---|---|---|
| `--method` | `simclr` | or `vicreg` |
| `--aug` | `standard` | or `preserving` (larger crops, weaker colour jitter, no grayscale) |
| `--rot90` | off | vertical flips and 90-degree rotations |
| `--width` | 32 | 2.80M parameters, 10.7 MiB. 40 gives 4.37M and 16.7 MiB; 44 is over the cap |
| `--stem-stride` | 1 | 2 is about 4x cheaper, at lower feature resolution |
| `--epochs`, `--batch-size`, `--lr` | 200, 128, 3e-4 | AdamW, 10 warm-up epochs, cosine decay |
| `--readout`, `--tta` | `last`, off | features written to `model.onnx` |

## Submitting

```bash
uv run train.py --name final --full --readout multi --tta          # same settings as the best held-out run
uv run python challenge/test_submission.py runs/final/model.onnx   # must pass before uploading
```

`--full` trains on all 7,500 images, so its score is on images the encoder has seen and is only a sanity check.
To export another variant of an existing run without retraining:
`uv run export.py runs/r0 --readout multi --tta --out submissions/r0_multi_tta.onnx`.

The leaderboard counts the **latest** successfully evaluated upload, not the best one, and allows five uploads a
day. Keep every uploaded file, and only upload a model whose held-out score beats the current one.

## Layout

```text
train.py            training, periodic scoring, export
export.py           re-export a checkpoint with another readout
src/models.py       encoder, submission wrapper, projector
src/augment.py      augmentation presets and the two-view dataset
src/losses.py       SimCLR (NT-Xent) and VICReg
src/official.py     imports from the challenge/ submodule
tests/              loss, export and format checks
scripts/train.sbatch
```
