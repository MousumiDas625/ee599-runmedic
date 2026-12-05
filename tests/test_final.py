"""Final-version features, offline (scripted model): resume after interruption without repeating
external actions, the memory rule, and the trace-driven change (run_id required in the report)."""
import asyncio
import json

import pytest
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from runmedic import lab
from runmedic.agent.fake_model import ScriptedModel, call
from runmedic.agent.graph import SimulatedCrash
from runmedic.agent.runner import run_agent
from runmedic.config import Settings
from runmedic.memory import Memory

SUBMIT = call("submit_job", run_id="ppo_halfcheetah_s3", overrides={"batch_size": 2048}, reason="OOM")
FINISH = call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom", evidence="OutOfMemoryError",
              action_taken="relaunched", details="halved batch size")


@pytest.fixture
def env(tmp_path):
    ws = lab.reset_workspace(tmp_path / "ws")
    s = Settings()
    s.trace_dir, s.report_dir = tmp_path / "traces", tmp_path / "reports"
    s.memory_path, s.outbox_dir = tmp_path / "mem.json", tmp_path / "outbox"
    return ws, s, tmp_path


def approve(_):
    return {"*": {"approved": True}}


def pending_jobs(ws):
    return [j for j in json.loads((ws / "cluster.json").read_text())["jobs"] if j["status"] == "PENDING"]


async def phase(db, script, s, ws, thread, **kw):
    async with AsyncSqliteSaver.from_conn_string(str(db)) as cp:
        return await run_agent(kw.pop("request", "fix ppo_halfcheetah_s3"), model=ScriptedModel(script=script),
                               settings=s, workspace=ws, checkpointer=cp, thread_id=thread, **kw)


def test_crash_after_submit_resume_does_not_resubmit(env):
    ws, s, tmp = env
    db = tmp / "cp.sqlite"
    with pytest.raises(SimulatedCrash):
        asyncio.run(phase(db, [[SUBMIT]], s, ws, "t1", approver=approve, crash_after_write=True))
    assert len(pending_jobs(ws)) == 1  # the cluster accepted it before the crash
    out = asyncio.run(phase(db, [[FINISH]], s, ws, "t1", approver=approve, resume=True, request=None))
    assert out["status"] == "done" and len(pending_jobs(ws)) == 1  # not sent again
    events = [json.loads(l)["kind"] for l in open(out["trace"])]
    assert "recovered_write" in events


def test_interrupted_at_approval_resumes_and_asks_again(env):
    ws, s, tmp = env
    db = tmp / "cp.sqlite"

    def walk_away(_):
        raise SimulatedCrash("terminal closed while the approval prompt was open")
    with pytest.raises(SimulatedCrash):
        asyncio.run(phase(db, [[SUBMIT]], s, ws, "t2", approver=walk_away))
    assert pending_jobs(ws) == []
    asked = []
    out = asyncio.run(phase(db, [[FINISH]], s, ws, "t2", resume=True, request=None,
                            approver=lambda p: asked.append(p) or approve(p)))
    assert len(asked) == 1 and len(pending_jobs(ws)) == 1 and out["status"] == "done"
    assert out["model_calls"] == 2  # the completed model call was not repeated


def test_resume_unknown_thread_fails_cleanly(env):
    ws, s, tmp = env
    with pytest.raises(ValueError, match="no saved progress"):
        asyncio.run(phase(tmp / "cp.sqlite", [[FINISH]], s, ws, "nope", resume=True, request=None))


def test_memory_preference_is_enforced_and_shown_to_model(env):
    ws, s, tmp = env
    Memory(s.memory_path).set_pref("max_gpus", "2")
    asked = []
    script = [[call("submit_job", run_id="ppo_humanoid_s5", overrides={"num_gpus": 4}, reason="quota")],
              [call("finish_report", run_id="ppo_humanoid_s5", diagnosis="quota_exceeded", evidence="QOS",
                    action_taken="no_action", details="needs <=2 GPUs")]]
    out = asyncio.run(run_agent("fix ppo_humanoid_s5", model=ScriptedModel(script=script), settings=s, workspace=ws,
                                approver=lambda p: asked.append(p) or approve(p)))
    assert asked == [] and pending_jobs(ws) == []
    assert "max_gpus=2" in out["tool_log"][0]["result"]
    start = json.loads(open(out["trace"]).readline())
    assert start["kind"] == "start"


def test_memory_records_approved_fix_and_can_be_deleted(env):
    ws, s, tmp = env
    asyncio.run(run_agent("fix ppo_halfcheetah_s3", model=ScriptedModel(script=[[SUBMIT], [FINISH]]), settings=s,
                          workspace=ws, approver=approve))
    m = Memory(s.memory_path)
    assert m.data["past_fixes"][0]["overrides"] == {"batch_size": 2048}
    assert "Past approved fix" in m.context()
    assert m.forget_fix("ppo_halfcheetah_s3") == 1
    m.set_pref("note", "prefer resuming")
    m.clear()
    assert Memory(s.memory_path).data == {"preferences": {}, "past_fixes": []}


def test_denied_fix_is_not_remembered(env):
    ws, s, tmp = env
    deny_finish = call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom", evidence="x",
                       action_taken="approval_denied", details="denied")
    asyncio.run(run_agent("fix ppo_halfcheetah_s3", model=ScriptedModel(script=[[SUBMIT], [deny_finish]]),
                          settings=s, workspace=ws))
    assert Memory(s.memory_path).data["past_fixes"] == []


def test_report_without_run_id_is_rejected_when_change_enabled(env):
    ws, s, tmp = env
    s.require_run_id = True
    bad = call("finish_report", diagnosis="oom", evidence="x", action_taken="no_action", details="d")
    out = asyncio.run(run_agent("x", model=ScriptedModel(script=[[bad], [FINISH]]), settings=s, workspace=ws))
    assert out["status"] == "done" and out["model_calls"] == 2
    assert out["final_report"]["run_id"] == "ppo_halfcheetah_s3"


def test_report_without_run_id_is_accepted_by_default(env):
    ws, s, tmp = env  # the change is undone by default (REQUIRE_RUN_ID=0)
    bad = call("finish_report", diagnosis="oom", evidence="x", action_taken="no_action", details="d")
    out = asyncio.run(run_agent("x", model=ScriptedModel(script=[[bad]]), settings=s, workspace=ws))
    assert out["status"] == "done" and out["final_report"]["run_id"] is None
