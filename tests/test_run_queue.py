import json
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_queue as q  # noqa: E402

# Stands in for train.py: the same rules about run folders, and per call it does what plan.json says.
FAKE_TRAIN = '''
import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--resume", action="store_true")
p.add_argument("--full", action="store_true"); p.add_argument("--epochs"); p.add_argument("--lr")
a = p.parse_args()
run, calls = Path("runs") / a.name, Path("calls.jsonl")
with open(calls, "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
if (run / "log.jsonl").exists() and not a.resume:
    raise SystemExit(f"{run} already holds a run.")
run.mkdir(parents=True, exist_ok=True)
if a.resume:
    open(run / "checkpoint.pt")  # fails without one, as torch.load would
plan = json.loads(Path("plan.json").read_text()).get(a.name, ["ok"])
n = sum(json.loads(line)[1] == a.name for line in calls.read_text().splitlines()) - 1
step = plan[min(n, len(plan) - 1)]
with open(run / "log.jsonl", "a") as f:
    f.write("{}\\n")
if step == "dies_before_checkpoint":
    sys.exit(1)
(run / "checkpoint.pt").write_text("x")
if step in ("dies_after_checkpoint", "always_fails"):
    sys.exit(1)
(run / "results.json").write_text("{}")
'''


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "train.py").write_text(FAKE_TRAIN)
    for name, value in dict(QUIET=1.0, RECHECK=0.4, POLL=0.1, RETRY_WAIT=0.05).items():
        monkeypatch.setattr(q, name, value)
    return tmp_path


def calls(repo):
    return [json.loads(line) for line in (repo / "calls.jsonl").read_text().splitlines()]


def test_queue_skips_finished_runs_continues_interrupted_ones_and_gives_up_on_broken_ones(repo, capsys):
    (repo / "plan.json").write_text(json.dumps({"b": ["dies_before_checkpoint", "ok"],
                                                "c": ["dies_after_checkpoint", "ok"], "d": ["always_fails"]}))
    (repo / "runs" / "a").mkdir(parents=True)
    (repo / "runs" / "a" / "results.json").write_text("{}")
    q.main(["a --epochs 800", "b --epochs 800 --full", "c", "d", "e --lr 1e-3"])
    assert [(c[1], "--resume" in c) for c in calls(repo)] == [
        ("b", False), ("b", False),            # no checkpoint yet: its folder is removed and it starts again
        ("c", False), ("c", True),             # continued from its checkpoint
        ("d", False), *[("d", True)] * 4,      # five attempts, then the queue moves on
        ("e", False)]
    assert calls(repo)[0] == ["--name", "b", "--epochs", "800", "--full"]
    out = capsys.readouterr().out
    assert "a: done" in out and "d: gave up after 5 attempts" in out and out.rstrip().endswith("finished")


def test_queue_waits_while_another_window_is_training(repo):
    (repo / "plan.json").write_text("{}")
    run = repo / "runs" / "a"
    run.mkdir(parents=True)
    (run / "checkpoint.pt").write_text("x")
    stop_at = time.time() + 1.5

    def other_window():  # logs every 0.2 s, then dies without finishing
        while time.time() < stop_at:
            with open(run / "log.jsonl", "a") as f:
                f.write("{}\\n")
            time.sleep(0.2)

    writer = threading.Thread(target=other_window)
    writer.start()
    q.main(["a --epochs 800"])
    writer.join()
    assert calls(repo) == [["--name", "a", "--epochs", "800", "--resume"]]
    assert (repo / "calls.jsonl").stat().st_mtime >= stop_at + q.QUIET - 0.3  # nothing started while it was alive


def test_queue_needs_runs_and_the_repository_folder(repo):
    with pytest.raises(SystemExit):
        q.main([])
    (repo / "train.py").unlink()
    with pytest.raises(SystemExit):
        q.main(["a"])
