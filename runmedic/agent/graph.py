"""The RunMedic agent loop, built as an explicit LangGraph state machine.

    START -> agent --(no tool call)--------------> nudge -> agent
                   --(finish_report)-------------> finish -> END
                   --(only read tools)-----------> tools -> agent
                   --(any write tool)------------> approval -> tools -> agent
                   --(limit reached)-------------> END  (status="limit_reached")

Everything the agent has done is kept in explicit state (counters, tool log,
completed write actions, approval decisions), checkpointed after every node.
"""
from __future__ import annotations

import asyncio
import json
import operator
import time
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

from runmedic import lab
from runmedic.agent.prompts import NUDGE, SYSTEM_PROMPT
from runmedic.agent.tracing import Tracer
from runmedic.config import Settings

WRITE_TOOLS = {"submit_job", "cancel_job", "delete_run"}

Diagnosis = Literal["oom", "nan_loss", "missing_file", "preempted", "time_limit", "quota_exceeded",
                    "env_dependency", "no_failure", "still_running", "needs_clarification", "unknown"]
Action = Literal["relaunched", "no_action", "approval_denied", "action_failed", "needs_clarification",
                 "cancelled", "deleted"]


class finish_report(BaseModel):
    """Call this exactly once, alone, as the final step. Summarizes the diagnosis for the user."""
    run_id: Optional[str] = Field(None, description="The run diagnosed, or null if unclear")
    diagnosis: Diagnosis = Field(description="Failure category")
    evidence: str = Field(description="The exact log line(s) or config value that support the diagnosis")
    action_taken: Action = Field(description="What was actually done (only 'relaunched' if submit_job succeeded)")
    details: str = Field(description="Explanation for the user: cause, fix, and next steps")
    question_for_user: Optional[str] = Field(None, description="Question to ask if more information is needed")


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    request: str
    model_calls: int
    tool_calls: int
    tokens_in: int
    tokens_out: int
    nudges: int
    started_at: float
    tool_log: Annotated[list, operator.add]          # every tool call with ok/error
    approvals: Annotated[list, operator.add]         # every approval request + decision
    completed_actions: Annotated[dict, operator.or_]  # idempotency key -> result of executed write
    decisions: dict                                  # tool_call_id -> {"approved": bool, "comment": str}
    final_report: Optional[dict]
    status: str                                      # running | done | limit_reached | error
    stop_reason: str


# --------------------------------------------------------------------------- helpers

def action_key(name: str, args: dict) -> str:
    return name + ":" + json.dumps(args, sort_keys=True)


def _schema(tool) -> dict:
    s = tool.args_schema
    return s if isinstance(s, dict) else s.model_json_schema()


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float), "object": dict,
               "boolean": bool, "array": list, "null": type(None)}


def check_args(tool, args: Any) -> list[str]:
    """Check tool-call arguments against the tool's JSON schema before calling it."""
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    schema = _schema(tool)
    props = schema.get("properties", {})
    errors = [f"missing required argument {r!r}" for r in schema.get("required", []) if r not in args]
    for k, v in args.items():
        if k not in props:
            errors.append(f"unknown argument {k!r}; expected {sorted(props)}")
            continue
        p = props[k]
        types = [p["type"]] if "type" in p else [a.get("type") for a in p.get("anyOf", []) if "type" in a]
        allowed: list = []
        for tname in types:
            t = _JSON_TYPES.get(tname)
            if t:
                allowed.extend(t if isinstance(t, tuple) else [t])
        if allowed and (not isinstance(v, tuple(allowed)) or (isinstance(v, bool) and bool not in allowed)):
            errors.append(f"argument {k!r} should be {'/'.join(types)}, got {type(v).__name__}")
    return errors


def tool_result_text(result: Any) -> str:
    if isinstance(result, list):  # MCP content blocks
        return "\n".join(b.get("text", json.dumps(b)) if isinstance(b, dict) else str(b) for b in result)
    return result if isinstance(result, str) else json.dumps(result, default=str)


def is_error_text(text: str) -> bool:
    return text.startswith("Error executing tool") or text.startswith("ERROR")


def describe_write(name: str, args: dict) -> dict:
    """Human-readable summary of a proposed write, shown at the approval prompt."""
    info: dict[str, Any] = {"tool": name, "args": args}
    try:
        if name == "submit_job":
            cfg = lab.get_run_config(args["run_id"])["config"]
            info["config_changes"] = {k: {"from": cfg.get(k), "to": v} for k, v in args.get("overrides", {}).items()}
            info["effect"] = f"Queue a new job for {args['run_id']} on the cluster (uses GPU hours)."
        elif name == "cancel_job":
            info["effect"] = f"Cancel cluster job {args.get('job_id')}."
        elif name == "delete_run":
            info["effect"] = f"PERMANENTLY delete run directory {args.get('run_id')} (cannot be undone)."
    except Exception as e:  # description is best-effort; validation happens separately
        info["note"] = f"could not describe: {e}"
    return info


# --------------------------------------------------------------------------- graph

def build_graph(model, tools: list, settings: Settings, tracer: Tracer, checkpointer=None):
    tools_by_name = {t.name: t for t in tools}
    llm = model.bind_tools(tools + [finish_report])

    def limit_reason(s: AgentState) -> str | None:
        if s.get("model_calls", 0) >= settings.max_model_calls:
            return f"model-call limit ({settings.max_model_calls}) reached"
        if s.get("tool_calls", 0) >= settings.max_tool_calls:
            return f"tool-call limit ({settings.max_tool_calls}) reached"
        if s.get("tokens_in", 0) + s.get("tokens_out", 0) >= settings.max_total_tokens:
            return f"token budget ({settings.max_total_tokens}) reached"
        if time.time() - s.get("started_at", time.time()) >= settings.max_seconds:
            return f"time limit ({settings.max_seconds}s) reached"
        return None

    async def agent(s: AgentState):
        reason = limit_reason(s)
        if reason:
            tracer.log("limit_reached", reason=reason, model_calls=s.get("model_calls", 0),
                       tool_calls=s.get("tool_calls", 0))
            return {"status": "limit_reached", "stop_reason": reason}
        msgs = [SystemMessage(SYSTEM_PROMPT)] + s["messages"]
        t = time.time()
        try:
            resp: AIMessage = await llm.ainvoke(msgs)
        except Exception as e:
            tracer.log("model_error", error=repr(e))
            return {"status": "error", "stop_reason": f"model call failed: {e}"}
        usage = getattr(resp, "usage_metadata", None) or {}
        tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        tracer.log("model_call", n=s.get("model_calls", 0) + 1, latency_s=round(time.time() - t, 3),
                   tokens_in=tin, tokens_out=tout, content=resp.content,
                   tool_calls=[{"name": c["name"], "args": c["args"]} for c in resp.tool_calls])
        return {"messages": [resp], "model_calls": s.get("model_calls", 0) + 1,
                "tokens_in": s.get("tokens_in", 0) + tin, "tokens_out": s.get("tokens_out", 0) + tout}

    def route(s: AgentState) -> str:
        if s.get("status") in ("limit_reached", "error"):
            return END
        last = s["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        if not calls:
            return "nudge" if s.get("nudges", 0) < 2 else "give_up"
        if len(calls) == 1 and calls[0]["name"] == "finish_report":
            return "finish"
        if any(c["name"] in WRITE_TOOLS for c in calls):
            return "approval"
        return "tools"

    async def nudge(s: AgentState):
        tracer.log("nudge", n=s.get("nudges", 0) + 1)
        return {"messages": [HumanMessage(NUDGE)], "nudges": s.get("nudges", 0) + 1}

    async def give_up(s: AgentState):
        tracer.log("stopped", reason="model stopped calling tools without a final report")
        return {"status": "error", "stop_reason": "no final report after repeated nudges"}

    async def approval(s: AgentState):
        """Ask the human about every valid write call. Invalid calls are rejected without asking."""
        calls = [c for c in s["messages"][-1].tool_calls if c["name"] in WRITE_TOOLS]
        decisions, to_ask = {}, []
        for c in calls:
            if action_key(c["name"], c["args"]) in s.get("completed_actions", {}):
                continue  # already executed earlier (e.g. before a crash): tools node returns the saved result
            errs = check_args(tools_by_name[c["name"]], c["args"]) if c["name"] in tools_by_name else ["unknown tool"]
            if not errs and c["name"] == "submit_job":
                errs = lab.validate_overrides(c["args"].get("run_id"), c["args"].get("overrides"))
            if errs:
                decisions[c["id"]] = {"approved": False, "invalid": True, "comment": "; ".join(errs)}
            else:
                to_ask.append({"id": c["id"], **describe_write(c["name"], c["args"])})
        new_approvals = []
        if to_ask:
            ids = tuple(p["id"] for p in to_ask)
            if ids not in tracer.seen:  # node re-runs on resume; log the request once
                tracer.seen.add(ids)
                tracer.log("approval_requested", proposals=to_ask)
            answer = interrupt({"type": "approval", "proposals": to_ask})  # pauses the graph here
            for p in to_ask:
                d = answer.get(p["id"], answer.get("*", {"approved": False, "comment": "no answer"}))
                decisions[p["id"]] = {"approved": bool(d.get("approved")), "comment": d.get("comment", "")}
                new_approvals.append({"tool_call_id": p["id"], "tool": p["tool"], "args": p["args"], **decisions[p["id"]]})
            tracer.log("approval_decision", decisions=new_approvals)
        return {"decisions": decisions, "approvals": new_approvals}

    async def run_tools(s: AgentState):
        calls = s["messages"][-1].tool_calls
        decisions = s.get("decisions") or {}
        out, log, done = [], [], {}
        n = s.get("tool_calls", 0)
        for c in calls:
            name, args, cid = c["name"], c["args"], c["id"]
            t = time.time()
            ok = False
            if name == "finish_report":
                text = "ERROR: finish_report must be called alone, after all other tool results are back."
            elif name not in tools_by_name:
                text = f"ERROR: unknown tool {name!r}. Available: {sorted(tools_by_name)}"
            elif name in WRITE_TOOLS and action_key(name, args) in s.get("completed_actions", {}):
                text = "ALREADY DONE (not repeated): " + s["completed_actions"][action_key(name, args)]
                ok = True
            elif name in WRITE_TOOLS and not decisions.get(cid, {}).get("approved"):
                d = decisions.get(cid, {})
                text = (f"ERROR: invalid request, not sent to the user: {d.get('comment')}" if d.get("invalid")
                        else f"DENIED by the user. Comment: {d.get('comment') or '(none)'}. "
                             "Do not retry this action; finish_report with action_taken='approval_denied'.")
            elif errs := check_args(tools_by_name[name], args):
                text = "ERROR: invalid arguments: " + "; ".join(errs)
            else:
                n += 1
                try:
                    res = await asyncio.wait_for(tools_by_name[name].ainvoke(args), settings.tool_timeout_s)
                    text = tool_result_text(res)
                    ok = not is_error_text(text)
                except asyncio.TimeoutError:
                    text = f"ERROR: {name} timed out after {settings.tool_timeout_s}s"
                except Exception as e:
                    text = f"ERROR: {name} raised {type(e).__name__}: {e}"
                if ok and name in WRITE_TOOLS:
                    done[action_key(name, args)] = text
            tracer.log("tool_call", name=name, args=args, ok=ok, latency_s=round(time.time() - t, 3),
                       result=text[:4000])
            log.append({"name": name, "args": args, "ok": ok, "result": text[:500]})
            out.append(ToolMessage(content=text, tool_call_id=cid, name=name))
        return {"messages": out, "tool_calls": n, "tool_log": log, "completed_actions": done, "decisions": {}}

    async def finish(s: AgentState):
        call = s["messages"][-1].tool_calls[0]
        try:
            report = finish_report(**call["args"]).model_dump()
        except ValidationError as e:
            msg = f"ERROR: finish_report arguments invalid: {e.errors()[:3]}"
            tracer.log("tool_call", name="finish_report", args=call["args"], ok=False, result=msg)
            return {"messages": [ToolMessage(content=msg, tool_call_id=call["id"], name="finish_report")]}
        tracer.log("final_report", report=report)
        return {"messages": [ToolMessage(content="Report delivered.", tool_call_id=call["id"], name="finish_report")],
                "final_report": report, "status": "done", "stop_reason": "finished"}

    def after_finish(s: AgentState) -> str:
        return END if s.get("status") == "done" else "agent"

    g = StateGraph(AgentState)
    for name, fn in [("agent", agent), ("nudge", nudge), ("give_up", give_up), ("approval", approval),
                     ("tools", run_tools), ("finish", finish)]:
        g.add_node(name, fn)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, ["nudge", "give_up", "finish", "approval", "tools", END])
    g.add_edge("nudge", "agent")
    g.add_edge("give_up", END)
    g.add_edge("approval", "tools")
    g.add_edge("tools", "agent")
    g.add_conditional_edges("finish", after_finish, [END, "agent"])
    return g.compile(checkpointer=checkpointer)
