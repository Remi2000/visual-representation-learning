# SSL image source ablation — preparation guide

The starter training script already supports `--data`; this experiment adds no
model changes. It retains the original official images and labels and appends
additional images with `label=-1`, which means the extra images are used only
for self-supervised pretraining. **External images must be permitted for the
intended experiment or submission.** Record the source in publications/reports.

## On Oscar / Linux

From the repository root, after the team's normal `uv`/CUDA setup:

```bash
uv run --no-sync python -m scripts.prepare_ssl
uv run --no-sync python train.py --name ssl_v1_validation --data data/ssl_train_v1.parquet --epochs 800 --lr 1e-3 --degrade 0.3
```

The first preparation run downloads the 248 MB Tiny ImageNet ZIP from Stanford
(or the Zenodo fallback) and verifies its published MD5, then loads only a
reproducible sample of 5,000 **training** images. The ZIP remains under
`data/cache/` for reuse. The result is
`data/ssl_train_v1.parquet` only, without a separate run-metadata file.
If the output already exists, use it directly in training. To regenerate it,
run preparation with `--force`. The downloaded archive remains cached.

**Important:** The `train.py` command above must be submitted using the team's
existing GPU Slurm script (`sbatch scripts/train.sbatch ...`), not run directly
on the Oscar login node. Consult the latest `scripts/train.sbatch` and queue
settings before submitting.

## Windows / PowerShell

```powershell
uv run --no-sync python -m pytest tests/test_prepare_ssl.py -q
uv run --no-sync python -m scripts.prepare_ssl
```

The download is only needed on the machine that prepares the training dataset.
Other team members can reuse the prepared Parquet on shared project storage,
or run the same command on their machine to create a local copy.

## Options

- `--limit 1000` selects 1,000 additional images for a quicker experiment.
- `--seed 42` selects a reproducible subset.
- `--output data/another_experiment.parquet` chooses an independent output.
- `--tiny-zip /path/to/tiny-imagenet-200.zip` avoids network access and uses an existing archive.
- `--extra-dir /path/to/images` uses a documented local image folder instead.
- `--cache-dir /path/to/cache` controls where downloads are cached.
- `--force` regenerates a prepared output after changed input data.

Only the **train** split of Tiny ImageNet is used. The external dataset's
class labels are discarded. The official challenge's original images and
existing labels are unchanged. For fair comparisons, hold the model, seed,
optimizer, training steps or total image exposures, and evaluation procedure
fixed. With more data, `--epochs 800` entails more steps; this is not a
compute-matched comparison by itself. Select models using independent holdout
accuracy, shifted-image accuracy, and cross-domain evaluation.

Generated Parquet files and dataset caches should stay outside Git. Do not
commit the downloaded ZIP, raw image directories, credentials, or hundreds of
megabytes of training data to the team repository. The preparation script does not create a separate run-metadata file.
Source details remain visible in the code, and the selected image subset is
deterministic for a fixed seed and dataset archive.
