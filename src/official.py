"""The organisers' scripts, imported unmodified from the `challenge/` git submodule.

Scoring and export always go through their code, so a local score is computed exactly like a leaderboard score.
"""

import sys
from pathlib import Path

CHALLENGE = Path(__file__).resolve().parents[1] / "challenge"
if not (CHALLENGE / "evaluate.py").is_file():
    raise SystemExit("challenge/ is empty. Run: git submodule update --init")
sys.path.insert(0, str(CHALLENGE))

import training_data  # noqa: E402
from evaluate import Ridge, embed, evaluate  # noqa: E402
from export_onnx import MEAN, STD, export_onnx  # noqa: E402

__all__ = ["MEAN", "STD", "Ridge", "embed", "evaluate", "export_onnx", "training_data"]
