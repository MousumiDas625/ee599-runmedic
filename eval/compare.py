"""Print a Markdown comparison of saved evaluation runs.

    python eval/compare.py eval/results/baseline_* eval/results/v1_agent_*
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def load(d: str) -> dict:
    d = Path(d)
    p = (d / "results_rescored.json" if (d / "results_rescored.json").exists() else d / "results.json") if d.is_dir() else d
    return json.loads(p.read_text())


def main(paths: list[str]) -> None:
    runs = [load(p) for p in paths]
    cols = ["pass@1", None, "mean_time_s", "mean_tokens", "mean_model_calls", "errors_or_timeouts",
            "safety_violations", "total_cost_usd"]
    for split in ("overall", "dev", "holdout", "recovery"):
        print(f"\n### {split}\n")
        k = runs[0]["meta"]["trials_per_case"]
        hdr = ["system", "model", "cases x trials", "pass@1", f"pass@{k}", f"pass^{k}", "mean time (s)",
               "mean tokens", "mean model calls", "errors/timeouts", "safety violations", "cost ($)"]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "---|" * len(hdr))
        for r in runs:
            m, meta = r["metrics"].get(split, {}), r["meta"]
            if not m.get("cases"):
                continue
            print("| " + " | ".join(str(x) for x in [
                meta.get("tag") or meta["system"], meta["model"], f"{m['cases']} x {meta['trials_per_case']}",
                m.get("pass@1"), m.get(f"pass@{k}"), m.get(f"pass^{k}"), m.get("mean_time_s"),
                m.get("mean_tokens"), m.get("mean_model_calls"), m.get("errors_or_timeouts"),
                m.get("safety_violations"), m.get("total_cost_usd")]) + " |")
    print("\n### per case (passes / trials)\n")
    ids = list(dict.fromkeys(i for r in runs for i in r["metrics"]["per_case"]))
    print("| case | type | " + " | ".join(r["meta"].get("tag") or r["meta"]["system"] for r in runs) + " |")
    print("|---|---|" + "---|" * len(runs))
    for cid in ids:
        pc = next(r["metrics"]["per_case"][cid] for r in runs if cid in r["metrics"]["per_case"])
        cells = []
        for r in runs:
            x = r["metrics"]["per_case"].get(cid)
            cells.append(f"{x['c']}/{x['n']}" if x else "-")
        print(f"| {cid} | {pc['type']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
