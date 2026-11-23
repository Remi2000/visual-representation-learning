"""Record where we stand on the public leaderboard, and which local file each leaderboard score belongs to.

    python scripts/leaderboard.py --submitted <submission id> submissions/x.onnx    # right after every upload
    python scripts/leaderboard.py                                                   # after a leaderboard refresh

The first form notes which file an upload was: the id is the "Submission: ..." the upload page answers with (it is
not a hash of the file, so it cannot be matched afterwards). Both forms append one row per leaderboard refresh to
experiments/leaderboard.csv (our score, rank, the top and median scores) and fill the leaderboard score into
experiments/submissions.csv, which holds one row per upload: the local score next to the leaderboard score.
Both files are tracked in git.
"""

import argparse
import csv
import json
import statistics
import urllib.request
from datetime import datetime, timezone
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


def describe(path):
    """What export.py (<file>.json) or train.py (results.json) recorded about a model file."""
    side = Path(f"{path}.json") if Path(f"{path}.json").exists() else path.parent / "results.json"
    if not side.exists():
        raise SystemExit(f"nothing is recorded about {path}: expected {path}.json or {side}")
    info = json.loads(side.read_text())
    export = ", ".join(f"{k} {info[k]}" for k in ("readout", "tta", "power", "size", "fp16") if k in info)
    return {"file": path.as_posix(), "run": ", ".join(info["runs"]) if "runs" in info else path.parent.name,
            "local_score": info.get("score", ""), "seen_images": info.get("scored_on_seen_images", info.get("full", "")),
            "note": export}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--id", default="14a0d1db004396e4", help="our participant id")
    p.add_argument("--submitted", nargs=2, metavar=("SUBMISSION_ID", "FILE"), help="note which file an upload was")
    p.add_argument("--note", help="with --submitted: what this upload changes against the previous one")
    a = p.parse_args()

    submissions = read(SUBMISSIONS)
    if a.submitted:
        row = next((s for s in submissions if s["submission_id"] == a.submitted[0]), None)
        if row is None:
            row = {"submission_id": a.submitted[0], "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            submissions.append(row)
        row.update(describe(Path(a.submitted[1])))
        row["note"] = "; ".join(filter(None, [a.note, row["note"]]))
        write(SUBMISSIONS, SUBMISSION_COLUMNS, submissions)
        print(f"recorded {row['file']} as submission {row['submission_id']}")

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
    if ours.get("logs"):
        print(f"evaluator log: {ours['logs']}")
    if rank and rank > 1:
        print(f"next above: {scored[rank - 2]['score']:.4f}; to reach the top third: {scores[len(scores) // 3 - 1]:.4f}")

    history = read(HISTORY)
    if all(row["updated_at"] != board["updated_at"] for row in history):
        history.append({"updated_at": board["updated_at"], "score": ours["score"], "rank": rank,
                        "entries": len(scored), "top": scores[0], "median": round(statistics.median(scores), 4),
                        "submission_id": ours["submission_id"]})
        write(HISTORY, list(history[0]), history)

    row = next((s for s in submissions if s["submission_id"] == ours["submission_id"]), None)
    if row is None:
        row = {"submission_id": ours["submission_id"]}
        submissions.append(row)
        print("the leaderboard shows an upload that was not recorded: run this again with --submitted <id> <file>")
    row["submitted_at"] = ours["submitted_at"]
    row["lb_score"] = ours["score"] if ours["score"] is not None else ""
    submissions.sort(key=lambda s: s["submitted_at"])
    write(SUBMISSIONS, SUBMISSION_COLUMNS, submissions)

    print("\nlocal score -> leaderboard score (change against the upload scored before it):")
    previous = None
    for s in submissions:
        seen = " (on seen images)" if str(s.get("seen_images")).lower() in ("true", "yes") else ""
        line = f"  {s['submitted_at'][:10]}  {s.get('file') or s.get('run') or '?':<36} local {s.get('local_score') or '?'}{seen}"
        if s.get("lb_score"):
            change = f" ({float(s['lb_score']) - previous:+.4f})" if previous is not None else ""
            previous = float(s["lb_score"])
            line += f"  ->  leaderboard {s['lb_score']}{change}"
        else:
            line += "  ->  not on the leaderboard (not scored yet, replaced by a later upload, or failed)"
        print(f"{line}\n      {s.get('note', '')}")


if __name__ == "__main__":
    main()
