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

To train several runs unattended on one machine, give them to `scripts/run_queue.py`, one quoted argument per run:
`uv run python scripts/run_queue.py "r0_vicreg --method vicreg" "r0_t05 --temperature 0.5"`. It skips finished
runs and continues interrupted ones from their checkpoint, so after a crash or a reboot the same command picks up
where it stopped.

LeJEPA with its authors' settings for a dataset of this size (four views, strong augmentation, a three-layer
projector down to 16 dimensions, learning rate 2e-3 per 256 images, weight decay 0.05):

```bash
uv run train.py --name lj_v4 --method lejepa --views 4 --aug strong --lr 1e-3 --weight-decay 0.05 \
    --proj-layers 3 --proj-hidden 2048 --proj-dim 16 --epochs 400
uv run train.py --name lj_mc --method lejepa --views 2 --local-views 6 --aug strong --lr 1e-3 --weight-decay 0.05 \
    --proj-layers 3 --proj-hidden 2048 --proj-dim 16 --epochs 400      # multi-crop: 2 full-size + 6 small views
```

Without `--full`, the ~750 labelled images are held out of training and used only for scoring, so scores are
measured on unseen images and comparable across runs. Labels never enter the training objective.

| Option | Default | Notes |
|---|---|---|
| `--method` | `simclr` | or `vicreg`, or `lejepa` (SIGReg plus a prediction loss, no negatives; see below) |
| `--views`, `--local-views` | 2, 0 | LeJEPA only: full-size views per image, and extra 48-pixel views of small crops (multi-crop) |
| `--lam` | 0.02 | LeJEPA only: weight of SIGReg against the prediction loss |
| `--proj-layers`, `--proj-hidden`, `--proj-dim` | 2, 512, 256 | the projector MLP, used in training only |
| `--aug` | `standard` | `preserving` is weaker (larger crops, less colour jitter, no grayscale); `strong` is the SimCLR paper's recipe (smaller crops, more jitter, blur) |
| `--rot90` | off | vertical flips and 90-degree rotations |
| `--width` | 32 | 2.80M parameters, 10.7 MiB. 40 gives 4.37M and 16.7 MiB; with `--fp16`, 60 gives 9.82M and 18.7 MiB |
| `--stem-stride` | 1 | 2 is about 4x cheaper, at lower feature resolution |
| `--epochs`, `--batch-size`, `--lr` | 200, 128, 3e-4 | AdamW, 10 warm-up epochs, cosine decay |
| `--readout` | `last` | features written to `model.onnx`: `last`, `multi`, or stage+pool tokens such as `2a,3a,4a,4m` (a = average, m = max, s = std) |
| `--tta` | `none` | `flip` or `d4`: average the features over test-time views; `flip+d4`: both averages, concatenated |
| `--power` | 1 | 0.5 takes the square root of the pooled features |
| `--exclude-domain` | none | leave `galaxy`, `natural` or `satellite` out of training (validation only, see below) |
| `--fp16` | off | store the weights in float16: half the file, same float32 computation |

## Tracing what changed the score

The leaderboard refreshes once a day and counts only the latest upload, so decisions are made on the held-out
score and the leaderboard is used to check that the held-out score can be trusted.

1. **One change per run.** Every run is the baseline `r0` plus one difference. `config.json` records the settings,
   the git commit, the machine and the GPU.
2. **Know the noise.** Run the baseline with three seeds (`--seed 17/29/43`). Their spread is what a difference has
   to beat.
3. **Read the table.** `uv run python scripts/summarize.py` lists every run with what it changed, its score, the
   difference to the baseline mean, and whether that is outside the noise. It merges into `experiments/runs.csv`.
4. **Sweep the export for free.** `uv run python scripts/sweep_export.py runs/r0 runs/r0_s29 runs/r0_s43` scores
   about 100 export variants of the same weights in a minute or two and writes `experiments/export_sweep.csv`.
5. **Tie each upload to a file.** The upload page answers with a submission id. Note it straight away:
   `uv run python scripts/leaderboard.py --submitted <id> submissions/x.onnx --note "what changed"`. After each
   refresh, `uv run python scripts/leaderboard.py` appends our score and rank to `experiments/leaderboard.csv` and
   fills the leaderboard score into `experiments/submissions.csv`, next to the local score of the same file.
6. **One change per upload.** Each upload differs from the one before it in one thing (the export, the training
   length, the width, ...), so each change in the leaderboard score has one cause.

`experiments/domains.json` maps the labelled classes to their domain (galaxy, satellite, natural), read off the
contact sheet that `uv run python scripts/class_sheet.py` writes. Class 8 has no labelled image and is not in it.
With it, `summarize.py` and `sweep_export.py` also report the accuracy per domain, which shows where a change
helped. Commit the `experiments/*.csv` files with the code that produced them.

## Scoring transfer to unseen classes

The leaderboard uses classes the encoder never saw, and it scores about 10 points below the held-out score. The
held-out images are new but their classes are not, so the held-out score cannot see that gap. Leaving a whole
domain out of training can:

```bash
uv run python scripts/run_queue.py "x0_g --exclude-domain galaxy" "x0_n --exclude-domain natural" "x0_s --exclude-domain satellite"
uv run python scripts/summarize.py      # adds an `unseen` column and one "unseen-domain score" line per set of three
```

Each run trains on two domains and is scored on all labelled images; `unseen` is its accuracy on the domain it
never trained on, and the mean over the three runs is the unseen-domain score of that configuration. Which domain
an unlabelled image belongs to comes from `experiments/image_domains.txt`, written by
`scripts/predict_domains.py` (a probe on a trained encoder, 99.9% leave-one-out accuracy on the labelled images).

## Submitting

```bash
uv run train.py --name final --full --readout multi --tta          # same settings as the best held-out run
uv run python challenge/test_submission.py runs/final/model.onnx   # must pass before uploading
```

`--full` trains on all 7,500 images, so its score is on images the encoder has seen and is only a sanity check.
To export another variant of existing runs without retraining (several runs make an ensemble):
`uv run export.py runs/r0 --readout multi --tta flip --out submissions/r0_multi_flip.onnx`. `--size 128` upscales
the image before the encoder; on two checkpoints it gained 1.3 and lost 0.1 points, so treat it as unproven.

The leaderboard counts the **latest** successfully evaluated upload, not the best one, and allows five uploads a
day. Keep every uploaded file, and only upload a model whose held-out score beats the current one.

## Layout

```text
train.py            training, periodic scoring, export
export.py           re-export checkpoints with another readout, or as an ensemble
src/models.py       encoder, readouts, submission wrapper, projector
src/submit.py       ONNX writing, float16 storage, per-class accuracy
src/augment.py      augmentation presets and the two-view dataset
src/losses.py       SimCLR (NT-Xent) and VICReg
src/official.py     imports from the challenge/ submodule
tests/              loss, export and format checks
scripts/            run table, export sweep, leaderboard tracker, class sheet, job scripts
experiments/        tracked results: runs.csv, export_sweep.csv, leaderboard.csv, submissions.csv
```
