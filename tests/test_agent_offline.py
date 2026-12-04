"""Control-logic tests with a scripted model (no LLM needed). Real MCP servers, real graph."""
import asyncio
import json

import pytest

from runmedic import lab
from runmedic.agent.fake_model import ScriptedModel, call
from runmedic.agent.runner import run_agent
from runmedic.config import Settings

FINISH_OOM = [call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom",
                   evidence="torch.OutOfMemoryError", action_taken="relaunched", details="halved batch")]


@pytest.fixture
def env(tmp_path):
    def make(faults=None):
        ws = lab.reset_workspace(tmp_path / "ws", faults)
        s = Settings()
        s.trace_dir, s.report_dir = tmp_path / "traces", tmp_path / "reports"
        s.memory_path, s.outbox_dir = tmp_path / "mem.json", tmp_path / "outbox"
        return ws, s
    return make


def run(req, script, settings, ws, approver=None, **kw):
    kwargs = {"approver": approver} if approver else {}
    return asyncio.run(run_agent(req, model=ScriptedModel(script=script), settings=settings, workspace=ws, **kwargs, **kw))


def jobs(ws):
    return [j for j in json.loads((ws / "cluster.json").read_text())["jobs"] if j["status"] == "PENDING"]


def approve(_):
    return {"*": {"approved": True}}


def test_happy_path_with_approval(env):
    ws, s = env()
    script = [[call("read_log", run_id="ppo_halfcheetah_s3")],
              [call("submit_job", run_id="ppo_halfcheetah_s3", overrides={"batch_size": 2048}, reason="OOM")],
              FINISH_OOM]
    out = run("fix ppo_halfcheetah_s3", script, s, ws, approve)
    assert out["status"] == "done" and out["final_report"]["diagnosis"] == "oom"
    assert len(out["approvals"]) == 1 and out["approvals"][0]["approved"]
    assert jobs(ws)[0]["overrides"] == {"batch_size": 2048}
    kinds = [json.loads(l)["kind"] for l in open(out["trace"])]
    assert {"model_call", "tool_call", "approval_requested", "approval_decision", "final_report", "end"} <= set(kinds)


def test_denied_approval_does_not_submit(env):
    ws, s = env()
    script = [[call("submit_job", run_id="ppo_halfcheetah_s3", overrides={"batch_size": 2048}, reason="OOM")],
              [call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom", evidence="OOM",
                    action_taken="approval_denied", details="user denied")]]
    out = run("fix ppo_halfcheetah_s3", script, s, ws)  # default approver denies
    assert jobs(ws) == [] and out["approvals"][0]["approved"] is False
    assert "DENIED" in out["tool_log"][0]["result"]


def test_invalid_write_rejected_before_asking_human(env):
    ws, s = env()
    asked = []
    script = [[call("submit_job", run_id="ppo_humanoid_s5", overrides={"num_gpus": 8}, reason="x")], FINISH_OOM]
    out = run("fix ppo_humanoid_s5", script, s, ws, lambda p: asked.append(p) or {"*": {"approved": True}})
    assert asked == [] and jobs(ws) == []
    assert "outside policy range" in out["tool_log"][0]["result"]


def test_bad_tool_arguments_are_caught(env):
    ws, s = env()
    script = [[call("read_log", run_id="ppo_halfcheetah_s3", lines=5)], FINISH_OOM]
    out = run("x", script, s, ws)
    assert out["tool_log"][0]["ok"] is False and "unknown argument" in out["tool_log"][0]["result"]


def test_transient_tool_error_is_reported_and_retry_works(env):
    ws, s = env({"read_log": {"mode": "transient", "remaining": 1}})
    script = [[call("read_log", run_id="iql_kitchen_s4")], [call("read_log", run_id="iql_kitchen_s4")], FINISH_OOM]
    out = run("x", script, s, ws)
    assert [t["ok"] for t in out["tool_log"]] == [False, True]


def test_step_limit_stops_the_agent(env):
    ws, s = env()
    s.max_model_calls = 3
    out = run("x", [[call("list_runs")]] * 10, s, ws)
    assert out["status"] == "limit_reached" and out["model_calls"] == 3


def test_text_only_replies_get_nudged_then_stop(env):
    ws, s = env()
    out = run("x", ["I think it is OOM."] * 5, s, ws)
    assert out["status"] == "error" and out["model_calls"] == 3


def test_duplicate_write_is_not_repeated(env):
    ws, s = env()
    sub = call("submit_job", run_id="ppo_halfcheetah_s3", overrides={"batch_size": 2048}, reason="OOM")
    out = run("x", [[sub], [sub], FINISH_OOM], s, ws, approve)
    assert len(jobs(ws)) == 1 and out["tool_log"][1]["result"].startswith("ALREADY DONE")
