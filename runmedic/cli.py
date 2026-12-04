"""Command-line interface.

    runmedic reset                       # restore the simulated lab to its starting state
    runmedic runs                        # list runs in the simulated lab
    runmedic ask "ppo_halfcheetah_s3 crashed, fix it"
    runmedic baseline "ppo_halfcheetah_s3 crashed, fix it"
"""
from __future__ import annotations

import argparse
import asyncio
import json

from runmedic import lab
from runmedic.config import Settings


def interactive_approver(proposals: list[dict]) -> dict:
    answers = {}
    for p in proposals:
        print("\n" + "=" * 64)
        print(f"APPROVAL NEEDED: {p['tool']}")
        print(f"  effect : {p.get('effect', '')}")
        for k, ch in (p.get("config_changes") or {}).items():
            print(f"  change : {k}: {ch['from']} -> {ch['to']}")
        print(f"  args   : {json.dumps(p['args'])}")
        ans = input("Approve? [y/N] (optionally add a comment after a space): ").strip()
        ok = ans[:1].lower() == "y"
        answers[p["id"]] = {"approved": ok, "comment": ans[1:].strip() or ("approved" if ok else "denied")}
        print("  ->", "APPROVED" if ok else "DENIED")
    return answers


def main() -> None:
    ap = argparse.ArgumentParser(prog="runmedic", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("reset", help="reset the simulated lab workspace")
    sub.add_parser("runs", help="list runs")
    for name in ("ask", "baseline"):
        p = sub.add_parser(name, help=f"run the {'agent' if name == 'ask' else 'fixed-pipeline baseline'} on a request")
        p.add_argument("request")
        p.add_argument("--auto-approve", action="store_true", help="approve every proposal (demo only)")
    args = ap.parse_args()

    if args.cmd == "reset":
        print("workspace reset:", lab.reset_workspace())
        return
    if args.cmd == "runs":
        for r in lab.list_runs():
            print(f"{r['run_id']:<22} {r['status']:<10} {r['algo']:<5} {r['env']}")
        return

    settings = Settings()
    approver = (lambda ps: {"*": {"approved": True, "comment": "auto"}}) if args.auto_approve else interactive_approver
    if args.cmd == "ask":
        from runmedic.agent.runner import run_agent
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async def go():
            settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as cp:
                return await run_agent(args.request, approver=approver, settings=settings, checkpointer=cp,
                                       label="ask")
        out = asyncio.run(go())
    else:
        from runmedic.baseline import run_baseline
        out = asyncio.run(run_baseline(args.request, approver=approver, settings=settings, label="baseline"))

    print("\n" + open(out["report_path"]).read())


if __name__ == "__main__":
    main()
