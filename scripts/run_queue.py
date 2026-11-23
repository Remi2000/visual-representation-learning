"""Train several runs one after another, and keep going after interruptions.

    python scripts/run_queue.py "r0_vicreg --method vicreg" "r0_t05 --temperature 0.5" "r0_w48 --width 48 --fp16"

Each argument is a run name followed by its train.py options. In order: a finished run is skipped, an interrupted
one continues from its last checkpoint (train.py saves one every --eval-every epochs), and one that never reached a
checkpoint starts again. So after a crash, a reboot or a closed window, the same command picks up where it stopped.

It first waits until nothing is training (no run has written a log line for 10 minutes), so it can be started
while another window is still working through runs. While it is open, Windows does not go to sleep from being
idle (closing the lid still does).
"""

import shutil
import subprocess
import sys
import time
from pathlib import Path

QUIET, RECHECK, POLL, RETRY_WAIT, ATTEMPTS = 600, 120, 60, 30, 5  # seconds, except ATTEMPTS: tries per run


def say(text):
    print(f"[queue {time.strftime('%H:%M')}] {text}", flush=True)


def quiet():
    logs = list(Path("runs").glob("*/log.jsonl"))
    return not logs or time.time() - max(p.stat().st_mtime for p in logs) >= QUIET


def main(queue):
    if not queue or not Path("train.py").exists():
        raise SystemExit(__doc__)
    if sys.platform == "win32":
        try:  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this process lives
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        except Exception as error:
            say(f"could not ask Windows to stay awake: {error}")

    say(f"starting in {RECHECK // 60} minutes, unless another run turns out to be training" if quiet() else
        f"another run is writing its log; waiting until that has stopped for {QUIET // 60} minutes")
    while True:
        if quiet():
            time.sleep(RECHECK)  # a laptop waking from sleep shows old logs for a moment: look twice
            if quiet():
                break
        else:
            time.sleep(POLL)

    for name, *options in (item.split() for item in queue):
        run = Path("runs") / name
        for attempt in range(1, ATTEMPTS + 1):
            if (run / "results.json").exists():
                break
            resume = (run / "checkpoint.pt").exists()
            if run.exists() and not resume:
                shutil.rmtree(run)  # it died before its first checkpoint: nothing to continue from
            say(f"{name}: {'continuing from its checkpoint' if resume else 'starting'} (attempt {attempt})")
            subprocess.run([sys.executable, "train.py", "--name", name, *options, *(["--resume"] if resume else [])])
            if not (run / "results.json").exists():
                time.sleep(RETRY_WAIT)
        done = (run / "results.json").exists()
        say(f"{name}: {'done' if done else f'gave up after {ATTEMPTS} attempts'}")
    say("finished")


if __name__ == "__main__":
    main(sys.argv[1:])
