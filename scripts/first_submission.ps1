# Windows + NVIDIA GPU: set up, train the baseline on all images, and check the file for upload.
# Run from the repository root in PowerShell:   .\scripts\first_submission.ps1
# Safe to run again: an interrupted training run is resumed.

function Test-Cuda { (uv run --no-sync python -c "import torch; print(torch.cuda.is_available())") -eq "True" }
function Stop-OnError($what) { if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $what"; exit 1 } }

git submodule update --init
Stop-OnError "git submodule update"
uv sync
Stop-OnError "uv sync"

# The default PyTorch wheel on Windows is CPU-only. Try the CUDA builds, newest first, until one sees the GPU.
if (-not (Test-Cuda)) {
    foreach ($tag in "cu132", "cu130", "cu128", "cu126") {
        Write-Host "Installing PyTorch $tag ..."
        uv pip install --reinstall torch torchvision --index-url "https://download.pytorch.org/whl/$tag"
        if ($LASTEXITCODE -eq 0 -and (Test-Cuda)) { break }
    }
}
if (-not (Test-Cuda)) {
    Write-Host "PyTorch cannot see the GPU. Install the CUDA build listed at https://pytorch.org/get-started/locally/ and run this script again."
    exit 1
}
uv run --no-sync python -c "import torch; print('PyTorch', torch.__version__, 'on', torch.cuda.get_device_name(0))"

if (Test-Path runs\smoke) { Remove-Item -Recurse -Force runs\smoke }
uv run --no-sync train.py --name smoke --epochs 2 --eval-every 1
Stop-OnError "smoke test"

$resume = @()
if (Test-Path runs\first\checkpoint.pt) { $resume = @("--resume") }
uv run --no-sync train.py --name first --full @resume
Stop-OnError "training"

uv run --no-sync python challenge/test_submission.py runs/first/model.onnx
Stop-OnError "submission check"
Write-Host "Upload runs\first\model.onnx at https://galilai-group.github.io/stable-challenge-image/"
