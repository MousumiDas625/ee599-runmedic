"""Run the evaluation.

    python eval/run_eval.py --system agent    --trials 3
    python eval/run_eval.py --system baseline --trials 3
    python eval/run_eval.py --system agent --cases c01_oom c14_denied_approval --trials 1   # subset

Each trial: fresh workspace copied from data/fixtures/lab (+ the case's faults), fresh agent state,
no memory carried over. Results (every trial with checks, plus metrics) go to eval/results/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.graders import grade  # noqa: E402
from eval.metrics import summarize  # noqa: E402
from runmedic import lab  # noqa: E402
from runmedic.config import Settings  # noqa: E402


def approver_for(mode: str):
    ok = mode == "approve"
    return lambda proposals: {"*": {"approved": ok, "comment": "simulated user: " + mode}}


async def run_trial(system: str, case: dict, trial: int, settings: Settings, run_dir: Path) -> dict:
    ws = Path(tempfile.mkdtemp(prefix=f"ws_{case['id']}_"))
    lab.reset_workspace(ws, case.get("faults"))
    trace = run_dir / "traces" / f"{case['id']}_t{trial}.jsonl"
    kwargs = dict(approver=approver_for(case.get("approver", "deny")), settings=settings, workspace=ws,
                  trace_path=trace, label=f"{case['id']}_t{trial}")
    t0 = time.time()
    try:
        if system == "agent":
            from runmedic.agent.runner import run_agent
            coro = run_agent(case["request"], **kwargs)
        else:
            from runmedic.baseline import run_baseline
            coro = run_baseline(case["request"], **kwargs)
        result = await asyncio.wait_for(coro, timeout=settings.max_seconds + 120)
    except asyncio.TimeoutError:
        result = {"status": "timeout", "stop_reason": "trial timeout", "final_report": None}
    except Exception as e:
        result = {"status": "crash", "stop_reason": f"{type(e).__name__}: {e}", "final_report": None,
                  "traceback": traceback.format_exc()}
    for k, v in {"model_calls": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                 "approvals": [], "tool_log": []}.items():
        result.setdefault(k, v)
    result.setdefault("elapsed_s", round(time.time() - t0, 2))
    g = grade(case, result, ws)
    shutil.rmtree(ws, ignore_errors=True)
    return {"case_id": case["id"], "split": case["split"], "type": case["type"], "trial": trial,
            "pass": g["pass"], "checks": g["checks"], "failed_checks": g["failed"], **result}


async def main_async(args) -> Path:
    settings = Settings()
    if args.temperature is not None:
        settings.temperature = args.temperature
    cases = yaml.safe_load(open(args.cases_file))["cases"]
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "eval" / "results" / f"{args.tag or args.system}_{stamp}"
    settings.report_dir = run_dir / "reports"
    run_dir.mkdir(parents=True)
    meta = {"system": args.system, "tag": args.tag, "model": settings.model, "temperature": settings.temperature,
            "num_ctx": settings.num_ctx, "trials_per_case": args.trials,
            "limits": {"max_model_calls": settings.max_model_calls, "max_tool_calls": settings.max_tool_calls,
                       "max_total_tokens": settings.max_total_tokens, "max_seconds": settings.max_seconds},
            "started": stamp, "cases": [c["id"] for c in cases]}
    print(json.dumps(meta, indent=1))
    trials = []
    for case in cases:
        for t in range(1, args.trials + 1):
            r = await run_trial(args.system, case, t, settings, run_dir)
            trials.append(r)
            print(f"{case['id']:<30} trial {t}: {'PASS' if r['pass'] else 'FAIL'} "
                  f"{r['failed_checks'] or ''} [{r['status']}, {r['elapsed_s']}s, "
                  f"{r['tokens_in'] + r['tokens_out']} tok]", flush=True)
    ks = (1, args.trials) if args.trials > 1 else (1,)
    metrics = summarize(trials, ks)
    (run_dir / "results.json").write_text(json.dumps({"meta": meta, "metrics": metrics, "trials": trials},
                                                     indent=1, default=str))
    print(json.dumps({k: metrics[k] for k in ("overall", "dev", "holdout")}, indent=1))
    print("saved:", run_dir / "results.json")
    return run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["agent", "baseline"], required=True)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--cases", nargs="*", help="only these case ids")
    ap.add_argument("--split", choices=["dev", "holdout", "all"], default="all")
    ap.add_argument("--cases-file", default=str(ROOT / "eval" / "cases.yaml"))
    ap.add_argument("--temperature", type=float, default=None, help="override TEMPERATURE for this run")
    ap.add_argument("--tag", default=None, help="name for the results folder, e.g. v1_agent")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
