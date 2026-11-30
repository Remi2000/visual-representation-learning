"""One table of every run: what it changed against the baseline, and what that did to the score.

    python scripts/summarize.py                  # baseline run: r0
    python scripts/summarize.py --baseline r0 --backfill

Runs that differ from the baseline only by seed form the baseline group. Its mean is what every other held-out
run is compared with, and its spread is the noise level: a difference within two standard deviations is reported
as "noise". Runs trained with --full are scored on images they have seen, so they are listed but not compared.

The table is also merged into experiments/runs.csv (rows from other machines are kept), which is tracked in git.
--backfill adds the per-class accuracies to finished runs that were made before they were recorded.
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NOT_A_CHANGE = {"name", "resume", "data", "workers", "eval_every", "full", "commit", "host", "torch", "gpu"}
DEFAULTS = {"power": 1.0, "fp16": False, "tta": "none", "views": 2, "local_views": 0, "lam": 0.02, "proj_layers": 2,
            "degrade": 0.0, "degrade_kinds": "noise,blur,lowres", "degrade_max": 1.0, "mask": 0.0, "blocks": "2,2,2,2", "local_scale": "0.05,0.3",
            "arch": "resnet", "vit_dim": 192, "vit_depth": 12, "vit_heads": 3, "patch": 8, "drop_path": 0.1}
CSV = Path("experiments/runs.csv")
DOMAINS = Path("experiments/domains.json")


def setting(cfg, key):
    value = cfg.get(key, DEFAULTS.get(key))
    return {True: "flip", False: "none"}.get(value, value) if key == "tta" else value


def read_run(run, backfill):
    cfg = json.loads((run / "config.json").read_text())
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()] if (run / "log.jsonl").exists() else []
    results_path = run / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    if backfill and results and "per_class" not in results and (run / "model.onnx").exists():
        from export import scoring_data
        from src.submit import per_class_accuracy
        results["per_class"] = per_class_accuracy(run / "model.onnx", scoring_data(run, cfg))
        results_path.write_text(json.dumps(results, indent=1))
    scores = [row["score"] for row in log if "score" in row]
    variants = results.get("variants", {})
    best = max(variants, key=variants.get) if variants else ""
    return {
        "cfg": cfg, "run": run.name, "host": cfg.get("host", ""), "commit": cfg.get("commit", ""),
        "mode": "full" if cfg["full"] else "held-out",
        "epochs": f"{log[-1]['epoch'] if log else 0}/{cfg['epochs']}",
        "score": results.get("score", scores[-1] if scores else None),
        "best_variant": best, "best_score": variants.get(best),
        "s_per_epoch": round(statistics.median(row["seconds"] for row in log), 1) if log else None,
        "MiB": round(results["onnx_bytes"] / 2**20, 1) if "onnx_bytes" in results else None,
        "per_class": results.get("per_class", {}),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", default="r0")
    p.add_argument("--backfill", action="store_true")
    a = p.parse_args()

    rows = [read_run(d, a.backfill) for d in sorted(Path("runs").glob("*")) if (d / "config.json").exists()]
    if not rows:
        raise SystemExit("no runs under runs/")
    base = next((r for r in rows if r["run"] == a.baseline), None)
    keys = sorted({k for r in rows for k in r["cfg"]} - NOT_A_CHANGE)
    for r in rows:
        changed = [k for k in keys if base and setting(r["cfg"], k) != setting(base["cfg"], k)]
        r["changes"] = ", ".join(f"{k}={setting(r['cfg'], k)}" for k in changed) if base else "?"
        r["is_baseline"] = bool(base) and r["mode"] == base["mode"] and set(changed) <= {"seed"}

    group = [r["score"] for r in rows if r["is_baseline"] and r["score"] is not None]
    mean = statistics.mean(group) if group else None
    noise = statistics.stdev(group) if len(group) > 1 else None
    for r in rows:
        comparable = mean is not None and r["score"] is not None and r["mode"] == base["mode"] and not r["is_baseline"]
        r["delta"] = round(r["score"] - mean, 4) if comparable else None
        r["verdict"] = "" if r["delta"] is None or noise is None else (
            "noise" if abs(r["delta"]) <= 2 * noise else "better" if r["delta"] > 0 else "worse")

    domains = json.loads(DOMAINS.read_text()) if DOMAINS.exists() else {}
    names = sorted(set(domains.values()))
    for r in rows:
        for name in names:
            accs = [acc for c, acc in r["per_class"].items() if domains.get(str(c)) == name]
            r[name] = round(statistics.mean(accs), 4) if accs else None

    for r in rows:  # a run trained without one domain: its accuracy on that domain, i.e. on classes it never saw
        r["unseen"] = r.get(r["cfg"].get("exclude_domain"))

    rows.sort(key=lambda r: (r["mode"] == "full", not r["is_baseline"], -(r["score"] or 0)))
    columns = ["run", "mode", "changes", "epochs", "score", "delta", "verdict", "best_variant", "best_score",
               *names, "unseen", "s_per_epoch", "MiB", "host", "commit"]
    table = [[("" if r[c] is None else f"{r[c]:+.4f}" if c == "delta" else str(r[c])) for c in columns] for r in rows]
    widths = [max(len(c), *(len(line[i]) for line in table)) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    for line in table:
        print("  ".join(v.ljust(w) for v, w in zip(line, widths)))
    if mean is not None:
        spread = f" +/- {noise:.4f} (std)" if noise is not None else "; run it with more seeds to measure the noise"
        print(f"\nbaseline {a.baseline}: {mean:.4f} over {len(group)} seed(s){spread}")
    else:
        print(f"\nno finished baseline run named {a.baseline}: deltas need one")

    # Leave-one-domain-out: runs that differ only in the excluded domain form a set; its mean is the transfer score.
    sets = {}
    for r in rows:
        if r["unseen"] is not None:
            rest = tuple((k, setting(r["cfg"], k)) for k in keys if k != "exclude_domain")
            sets.setdefault(rest, {})[r["cfg"]["exclude_domain"]] = r
    for members in sets.values():
        if len(members) == len(names):
            unseen = {d: r["unseen"] for d, r in sorted(members.items())}
            print(f"unseen-domain score {statistics.mean(unseen.values()):.4f}  ("
                  + ", ".join(f"{d} {v}" for d, v in unseen.items()) + f")  runs: {', '.join(r['run'] for r in members.values())}")

    merged = {}
    if CSV.exists():
        with open(CSV, newline="") as f:
            merged = {(row["host"], row["run"]): row for row in csv.DictReader(f)}
    for r in rows:
        merged[(r["host"], r["run"])] = {c: ("" if r[c] is None else r[c]) for c in columns}
    CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(c for row in merged.values() for c in row))
    with open(CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fields, restval="")
        writer.writeheader()
        writer.writerows(merged.values())
    print(f"merged into {CSV}")


if __name__ == "__main__":
    main()
