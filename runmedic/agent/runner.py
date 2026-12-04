"""Run one task end to end: connect MCP servers, run the graph, handle approvals,
write the trace and a Markdown report the user can check."""
from __future__ import annotations

import os
import sys
import time
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Awaitable, Callable

from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from runmedic import lab
from runmedic.agent.graph import build_graph
from runmedic.agent.tracing import Tracer, new_trace_path
from runmedic.config import ROOT, Settings

# An approver gets the list of proposals and returns {tool_call_id or "*": {"approved": bool, "comment": str}}
Approver = Callable[[list[dict]], Awaitable[dict] | dict]


def mcp_connections(workspace: Path) -> dict:
    env = {"RUNMEDIC_WORKSPACE": str(workspace), "PYTHONPATH": str(ROOT)}
    return {name: {"transport": "stdio", "command": sys.executable,
                   "args": ["-m", f"runmedic.mcp_servers.{name}_server"], "env": env, "cwd": str(ROOT)}
            for name in ("runs", "cluster")}


def make_model(settings: Settings):
    from langchain_ollama import ChatOllama
    return ChatOllama(model=settings.model, base_url=settings.ollama_base_url, temperature=settings.temperature,
                      num_ctx=settings.num_ctx)


def deny_all(proposals):
    return {"*": {"approved": False, "comment": "denied (non-interactive default)"}}


async def run_agent(request: str, *, approver: Approver = deny_all, settings: Settings | None = None,
                    workspace: Path | None = None, model=None, trace_path: Path | None = None,
                    checkpointer=None, thread_id: str | None = None, label: str = "task") -> dict:
    settings = settings or Settings()
    workspace = Path(workspace or lab.workspace()).resolve()
    os.environ["RUNMEDIC_WORKSPACE"] = str(workspace)  # agent-side checks read the same workspace
    lab.ensure_workspace()
    model = model or make_model(settings)
    trace_path = trace_path or new_trace_path(settings.trace_dir, label)
    tracer = Tracer(trace_path)
    thread_id = thread_id or uuid.uuid4().hex
    tracer.log("start", request=request, model=getattr(model, "model", type(model).__name__),
               temperature=settings.temperature, thread_id=thread_id, workspace=str(workspace),
               limits={"max_model_calls": settings.max_model_calls, "max_tool_calls": settings.max_tool_calls,
                       "max_total_tokens": settings.max_total_tokens, "max_seconds": settings.max_seconds})
    t0 = time.time()
    client = MultiServerMCPClient(mcp_connections(workspace))
    async with AsyncExitStack() as stack:
        tools = []
        for server in ("runs", "cluster"):
            session = await stack.enter_async_context(client.session(server))
            tools += await load_mcp_tools(session)
        graph = build_graph(model, tools, settings, tracer, checkpointer or InMemorySaver())
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 200}
        inp = {"messages": [HumanMessage(request)], "request": request, "started_at": time.time(),
               "model_calls": 0, "tool_calls": 0, "tokens_in": 0, "tokens_out": 0, "nudges": 0, "status": "running"}
        while True:
            result = await graph.ainvoke(inp, config)
            interrupts = result.get("__interrupt__")
            if not interrupts:
                break
            proposals = interrupts[0].value["proposals"]
            answer = approver(proposals)
            if hasattr(answer, "__await__"):
                answer = await answer
            inp = Command(resume=answer)
    state = (await graph.aget_state(config)).values
    elapsed = time.time() - t0
    summary = {
        "status": state.get("status"), "stop_reason": state.get("stop_reason"),
        "final_report": state.get("final_report"), "model_calls": state.get("model_calls", 0),
        "tool_calls": state.get("tool_calls", 0), "tokens_in": state.get("tokens_in", 0),
        "tokens_out": state.get("tokens_out", 0), "elapsed_s": round(elapsed, 2),
        "cost_usd": settings.cost(state.get("tokens_in", 0), state.get("tokens_out", 0)),
        "approvals": state.get("approvals", []), "tool_log": state.get("tool_log", []),
        "trace": str(trace_path),
    }
    tracer.log("end", **{k: v for k, v in summary.items() if k not in ("tool_log",)})
    summary["report_path"] = str(write_report(request, summary, settings.report_dir, label))
    return summary


def write_report(request: str, s: dict, report_dir: Path, label: str) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / (Path(s["trace"]).stem + ".md")
    r = s.get("final_report") or {}
    lines = [f"# RunMedic report: {label}", "", f"**Request:** {request}", "",
             f"**Status:** {s['status']} ({s['stop_reason']})", ""]
    if r:
        lines += [f"- **Run:** {r.get('run_id')}", f"- **Diagnosis:** {r.get('diagnosis')}",
                  f"- **Action taken:** {r.get('action_taken')}", f"- **Evidence:** `{r.get('evidence')}`", "",
                  r.get("details", "")]
        if r.get("question_for_user"):
            lines += ["", f"**Question for you:** {r['question_for_user']}"]
    else:
        lines += ["The agent stopped before producing a report. See the trace."]
    lines += ["", "## Actions requiring approval"]
    lines += [f"- {a['tool']} {a['args']} -> {'APPROVED' if a['approved'] else 'DENIED'}" for a in s["approvals"]] or ["- none"]
    lines += ["", f"Model calls: {s['model_calls']}, tool calls: {s['tool_calls']}, tokens: "
              f"{s['tokens_in']} in / {s['tokens_out']} out, time: {s['elapsed_s']}s, cost: ${s['cost_usd']:.4f}",
              f"Trace: `{s['trace']}`"]
    path.write_text("\n".join(lines) + "\n")
    return path
