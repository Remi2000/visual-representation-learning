"""Record where we stand on the public leaderboard, and which local file each leaderboard score belongs to.

    python scripts/leaderboard.py

Appends one row per leaderboard refresh to experiments/leaderboard.csv (our score, rank, the top and median
scores), and keeps experiments/submissions.csv: one row per submission with its local score next to its
leaderboard score. A new submission is matched to a local file by SHA-256 when one matches; otherwise fill in the
`file`, `run`, `local_score` and `note` columns by hand. Both files are tracked in git.
"""

import argparse
import csv
import hashlib
import json
import statistics
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/galilai-group/stable-challenge-image/main/docs/leaderboard.json"
HISTORY = Path("experiments/leaderboard.csv")
SUBMISSIONS = Path("experiments/submissions.csv")
SUBMISSION_COLUMNS = ["submission_id", "submitted_at", "lb_score", "file", "run", "local_score", "seen_images", "note"]


def read(path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def local_match(submission_id):
    """The local model whose SHA-256 is the submission id, with what is recorded about it."""
    for path in [*Path("runs").glob("*/model.onnx"), *Path("submissions").glob("*.onnx")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != submission_id:
            continue
        side = Path(f"{path}.json") if Path(f"{path}.json").exists() else path.parent / "results.json"
        info = json.loads(side.read_text()) if side.exists() else {}
        seen = info.get("scored_on_seen_images", info.get("full", ""))
        run = ", ".join(info["runs"]) if "runs" in info else path.parent.name
        return {"file": path.as_posix(), "run": run, "local_score": info.get("score", ""), "seen_images": seen}
    return {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", default="14a0d1db004396e4", help="our participant id")
    a = p.parse_args()

    with urllib.request.urlopen(URL, timeout=30) as response:
        board = json.load(response)
    scored = sorted((r for r in board["rows"] if r.get("score") is not None), key=lambda r: -r["score"])
    ours = next((r for r in board["rows"] if r["participant_id"] == a.id), None)
    scores = [r["score"] for r in scored]
    print(f"leaderboard updated {board['updated_at']}: {len(scored)} scored entries, top {scores[0]:.4f}, "
          f"median {statistics.median(scores):.4f}")
    if ours is None:
        raise SystemExit(f"participant {a.id} is not on it")
    rank = scored.index(ours) + 1 if ours in scored else None
    print(f"ours: {ours['score']} ({ours['status']}), rank {rank}/{len(scored)}, submitted {ours['submitted_at']}")
    if rank and rank > 1:
        print(f"next above: {scored[rank - 2]['score']:.4f}; to reach the top third: {scores[len(scores) // 3 - 1]:.4f}")

    history = read(HISTORY)
    if all(row["updated_at"] != board["updated_at"] for row in history):
        history.append({"updated_at": board["updated_at"], "score": ours["score"], "rank": rank,
                        "entries": len(scored), "top": scores[0], "median": round(statistics.median(scores), 4),
                        "submission_id": ours["submission_id"]})
        write(HISTORY, list(history[0]), history)

    submissions = read(SUBMISSIONS)
    row = next((s for s in submissions if s["submission_id"] == ours["submission_id"]), None)
    if row is None:
        row = {"submission_id": ours["submission_id"], "submitted_at": ours["submitted_at"]}
        submissions.append(row)
        print("new submission recorded")
    if not row.get("file"):
        row.update(local_match(ours["submission_id"]))
        print(f"local file: {row['file']}" if row.get("file") else
              "no local file has this submission's hash: fill in its row by hand")
    row["lb_score"] = ours["score"] if ours["score"] is not None else ""
    write(SUBMISSIONS, SUBMISSION_COLUMNS, submissions)

    print("\nlocal score vs leaderboard score:")
    for s in submissions:
        seen = " (on seen images)" if str(s.get("seen_images")).lower() in ("true", "yes") else ""
        print(f"  {s['submitted_at'][:10]}  {s.get('run') or '?':<24} local {s.get('local_score') or '?'}{seen}  ->  leaderboard {s['lb_score']}")


if __name__ == "__main__":
    main()
