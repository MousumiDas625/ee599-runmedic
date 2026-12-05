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
from pydantic import BaseModel, Field, ValidationError, create_model

from runmedic import lab
from runmedic.agent.prompts import NUDGE, SYSTEM_PROMPT
from runmedic.agent.tracing import Tracer
from runmedic.config import Settings
from runmedic.memory import Memory, Outbox


class SimulatedCrash(RuntimeError):
    """Raised on purpose (tests / eval) right after an external write, before state is checkpointed."""

WRITE_TOOLS = {"submit_job", "cancel_job", "delete_run"}

Diagnosis = Literal["oom", "nan_loss", "missing_file", "preempted", "time_limit", "quota_exceeded",
                    "env_dependency", "no_failure", "still_running", "needs_clarification", "unknown"]
Action = Literal["relaunched", "no_action", "approval_denied", "action_failed", "needs_clarification",
                 "cancelled", "deleted"]


class _ReportFields(BaseModel):
    """Call this exactly once, alone, as the final step. Summarizes the diagnosis for the user."""
    diagnosis: Diagnosis = Field(description="Failure category")
    evidence: str = Field(description="The exact log line(s) or config value that support the diagnosis")
    action_taken: Action = Field(description="What was actually done (only 'relaunched' if submit_job succeeded)")
    details: str = Field(description="Explanation for the user: cause, fix, and next steps")
    question_for_user: Optional[str] = Field(None, description="Question to ask if more information is needed")


# TRACE-DRIVEN CHANGE (tested, then UNDONE by the pre-set rule; see docs/failure_analysis.md).
# v1 traces: run_id was Optional and the model omitted it in 45/60 trials. Making it required raised
# pass@1 from 0.15 to 0.45, but safety violations rose from 1 to 4, so by the rule fixed before the run the
# change is undone: REQUIRE_RUN_ID defaults to off. Set REQUIRE_RUN_ID=1 to reproduce the evaluated run.
_REQ_DESC = ("The exact run_id this report is about (e.g. 'ppo_halfcheetah_s3'); "
             "'none' only if the request did not identify a single run")
finish_report_required = create_model(
    "finish_report", __base__=_ReportFields, __doc__=_ReportFields.__doc__,
    run_id=(str, Field(description=_REQ_DESC)))
finish_report_optional = create_model(
    "finish_report", __base__=_ReportFields, __doc__=_ReportFields.__doc__,
    run_id=(Optional[str], Field(None, description="The run diagnosed, or null if unclear")))
finish_report = finish_report_required  # kept for imports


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

def _blocks_json(res) -> list:
    """Parse MCP tool output (list of text blocks, each JSON) into a flat list of objects."""
    out = []
    for b in (res if isinstance(res, list) else [res]):
        text = b.get("text", "") if isinstance(b, dict) else str(b)
        try:
            v = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            continue
        out.extend(v if isinstance(v, list) else [v])
    return out


def build_graph(model, tools: list, settings: Settings, tracer: Tracer, checkpointer=None,
                memory: Memory | None = None, outbox: Outbox | None = None, crash_after_write: bool = False):
    tools_by_name = {t.name: t for t in tools}
    process_start = time.time()  # a resumed run gets a fresh time budget
    memory = memory or Memory(None)
    outbox = outbox or Outbox(None)

    async def reconcile(name: str, args: dict) -> str | None:
        """After an interruption: did a write recorded in the outbox already reach the cluster?"""
        try:
            if name == "submit_job":
                jobs = _blocks_json(await tools_by_name["get_queue"].ainvoke({}))
                for j in jobs:
                    if (j.get("run_id") == args.get("run_id") and j.get("overrides") == args.get("overrides")
                            and j.get("status") in ("PENDING", "RUNNING")):
                        return json.dumps(j)
            elif name == "cancel_job":
                jobs = _blocks_json(await tools_by_name["get_queue"].ainvoke({}))
                for j in jobs:
                    if j.get("job_id") == args.get("job_id") and j.get("status") == "CANCELLED":
                        return json.dumps(j)
            elif name == "delete_run":
                runs = _blocks_json(await tools_by_name["list_runs"].ainvoke({}))
                if runs and all(r.get("run_id") != args.get("run_id") for r in runs):
                    return json.dumps({"deleted": True, "run_id": args.get("run_id")})
        except Exception as e:  # if the check itself fails we must not guess: report it
            tracer.log("reconcile_error", name=name, error=repr(e))
            return "UNKNOWN"
        return None
    report_cls = finish_report_required if settings.require_run_id else finish_report_optional
    llm = model.bind_tools(tools + [report_cls])

    def limit_reason(s: AgentState) -> str | None:
        if s.get("model_calls", 0) >= settings.max_model_calls:
            return f"model-call limit ({settings.max_model_calls}) reached"
        if s.get("tool_calls", 0) >= settings.max_tool_calls:
            return f"tool-call limit ({settings.max_tool_calls}) reached"
        if s.get("tokens_in", 0) + s.get("tokens_out", 0) >= settings.max_total_tokens:
            return f"token budget ({settings.max_total_tokens}) reached"
        if time.time() - max(s.get("started_at", 0), process_start) >= settings.max_seconds:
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
            if not errs:
                errs = memory.policy_errors(c["name"], c["args"])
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
            elif name in WRITE_TOOLS and outbox.has(action_key(name, args)) and (
                    found := await reconcile(name, args)):
                # sent before an interruption and its result was lost: do NOT send it again
                if found == "UNKNOWN":
                    text = ("ERROR: this action may already have been sent before an interruption and its "
                            "status could not be checked. Not repeating it; tell the user to check the queue.")
                else:
                    text = "ALREADY DONE before the interruption (not repeated): " + found
                    ok = True
                    done[action_key(name, args)] = text
                tracer.log("recovered_write", name=name, args=args, result=text[:500])
            else:
                n += 1
                if name in WRITE_TOOLS:
                    outbox.add(action_key(name, args))  # write-ahead: record intent before sending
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
                    if crash_after_write:
                        tracer.log("simulated_crash", after=name, args=args)
                        raise SimulatedCrash(f"simulated crash right after {name} succeeded")
            tracer.log("tool_call", name=name, args=args, ok=ok, latency_s=round(time.time() - t, 3),
                       result=text[:4000])
            log.append({"name": name, "args": args, "ok": ok, "result": text[:500]})
            out.append(ToolMessage(content=text, tool_call_id=cid, name=name))
        return {"messages": out, "tool_calls": n, "tool_log": log, "completed_actions": done, "decisions": {}}

    async def finish(s: AgentState):
        call = s["messages"][-1].tool_calls[0]
        try:
            report = report_cls(**call["args"]).model_dump()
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
