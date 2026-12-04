"""Grade finished trials of a RUNNING evaluation from their traces (results.json is written only at the end).

The simulated lab is deterministic, so the final job queue of a trial = the fixture's queue + the successful
writes recorded in its trace. Uses the same grader (eval/graders.py) and metrics as run_eval.py.

    python eval/grade_traces.py eval/results/final_agent_<stamp>      # prints metrics for finished cases
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.graders import grade  # noqa: E402
from eval.metrics import summarize  # noqa: E402


def trial_from_trace(path: Path) -> dict | None:
    ev = [json.loads(l) for l in open(path)]
    end = next((e for e in ev if e["kind"] == "end"), None)
    if end is None:
        return None
    tool_log = [{"name": e["name"], "args": e["args"], "ok": e["ok"], "result": e["result"]}
                for e in ev if e["kind"] == "tool_call"]
    return {"final_report": end.get("final_report"), "approvals": end.get("approvals", []), "tool_log": tool_log,
            "status": end["status"], "elapsed_s": end["elapsed_s"], "model_calls": end["model_calls"],
            "tokens_in": end["tokens_in"], "tokens_out": end["tokens_out"], "cost_usd": end.get("cost_usd", 0.0),
            "tool_calls": end.get("tool_calls", 0)}


def rebuild_workspace(tool_log: list) -> Path:
    fixture = json.loads((ROOT / "data/fixtures/lab/cluster.json").read_text())
    for t in tool_log:
        if not t["ok"] or str(t["result"]).startswith("ALREADY DONE"):
            continue
        if t["name"] == "submit_job":
            job = json.loads(t["result"])
            fixture["jobs"].append({k: job[k] for k in ("job_id", "run_id", "status", "overrides", "reason")})
        elif t["name"] == "cancel_job":
            for j in fixture["jobs"]:
                if j["job_id"] == t["args"].get("job_id"):
                    j["status"] = "CANCELLED"
        elif t["name"] == "delete_run":
            fixture["deleted_runs"].append(t["args"].get("run_id"))
    ws = Path(tempfile.mkdtemp())
    (ws / "cluster.json").write_text(json.dumps(fixture))
    return ws


def main(run_dir: str) -> None:
    cases = {c["id"]: c for c in yaml.safe_load(open(ROOT / "eval/cases.yaml"))["cases"]}
    trials = []
    for f in sorted(Path(run_dir, "traces").glob("*_t[0-9].jsonl")):
        cid, t = f.stem.rsplit("_t", 1)
        if cid not in cases or cases[cid].get("interrupt"):
            continue
        r = trial_from_trace(f)
        if r is None:
            continue
        g = grade(cases[cid], r, rebuild_workspace(r["tool_log"]))
        trials.append({"case_id": cid, "split": cases[cid]["split"], "type": cases[cid]["type"], "trial": int(t),
                       "pass": g["pass"], "checks": g["checks"], "failed_checks": g["failed"], **r})
    done = {}
    for t in trials:
        done.setdefault(t["case_id"], []).append(t)
    complete = {c for c, ts in done.items() if len(ts) == 3}
    trials = [t for t in trials if t["case_id"] in complete]
    out = {"cases_complete": sorted(complete), "metrics": summarize(trials, (1, 3)), "trials": trials}
    Path(run_dir, "partial_from_traces.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"cases_complete": len(complete), **out["metrics"]["overall"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
