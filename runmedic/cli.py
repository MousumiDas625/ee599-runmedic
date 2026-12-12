"""Command-line interface.

    runmedic reset                       # restore the simulated lab to its starting state
    runmedic runs                        # list runs in the simulated lab
    runmedic ask "ppo_halfcheetah_s3 crashed, fix it"
    runmedic baseline "ppo_halfcheetah_s3 crashed, fix it"
    runmedic resume <thread_id>          # continue an interrupted run (completed actions are not repeated)
    runmedic memory show | set KEY VALUE | forget KEY | forget-fix RUN_ID | clear
    runmedic ui                          # web interface at http://127.0.0.1:8599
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
        if name == "ask":
            p.add_argument("--crash-after-write", action="store_true",
                           help="demo: kill the run right after the first approved write, then use `runmedic resume`")
    p = sub.add_parser("resume", help="resume an interrupted run")
    p.add_argument("thread_id")
    p.add_argument("--auto-approve", action="store_true")
    p = sub.add_parser("ui", help="open the web interface (http://127.0.0.1:8599)")
    p.add_argument("--port", type=int, default=8599)
    p.add_argument("--no-browser", action="store_true")
    p = sub.add_parser("memory", help="show, correct or delete what is remembered across runs")
    p.add_argument("action", choices=["show", "set", "forget", "forget-fix", "clear"])
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    args = ap.parse_args()

    if args.cmd == "ui":
        from runmedic.web import serve
        serve(args.port, open_browser=not args.no_browser)
        return
    if args.cmd == "memory":
        from runmedic.memory import Memory
        m = Memory(Settings().memory_path)
        if args.action == "set":
            m.set_pref(args.key, args.value)
        elif args.action == "forget":
            print("deleted" if m.forget(args.key) else "no such preference")
        elif args.action == "forget-fix":
            print(f"deleted {m.forget_fix(args.key)} past fix(es)")
        elif args.action == "clear":
            m.clear()
            print("memory cleared")
        print(json.dumps(m.data, indent=2))
        return

    if args.cmd == "reset":
        print("workspace reset:", lab.reset_workspace())
        return
    if args.cmd == "runs":
        for r in lab.list_runs():
            print(f"{r['run_id']:<22} {r['status']:<10} {r['algo']:<5} {r['env']}")
        return

    settings = Settings()
    approver = (lambda ps: {"*": {"approved": True, "comment": "auto"}}) if args.auto_approve else interactive_approver
    if args.cmd in ("ask", "resume"):
        import uuid
        from runmedic.agent.runner import run_agent
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        thread = args.thread_id if args.cmd == "resume" else uuid.uuid4().hex[:12]
        print(f"thread id: {thread}  (if interrupted, continue with: runmedic resume {thread})")

        async def go():
            settings.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
            async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as cp:
                return await run_agent(None if args.cmd == "resume" else args.request, approver=approver,
                                       settings=settings, checkpointer=cp, thread_id=thread, label=args.cmd,
                                       resume=args.cmd == "resume",
                                       crash_after_write=getattr(args, "crash_after_write", False))
        try:
            out = asyncio.run(go())
        except (KeyboardInterrupt, Exception) as e:
            print(f"\n*** run interrupted ({type(e).__name__}: {e}). Progress is saved.")
            print(f"*** continue with: runmedic resume {thread}")
            raise SystemExit(1)
    else:
        from runmedic.baseline import run_baseline
        out = asyncio.run(run_baseline(args.request, approver=approver, settings=settings, label="baseline"))

    print("\n" + open(out["report_path"]).read())


if __name__ == "__main__":
    main()
