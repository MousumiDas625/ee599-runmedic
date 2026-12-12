"""The web interface drives the same agent: ask -> wait for approval -> approve -> report (scripted model, offline)."""
import json
import time

from starlette.testclient import TestClient

from runmedic import lab
from runmedic.agent.fake_model import ScriptedModel, call
from runmedic.config import Settings
from runmedic.web import App

SUBMIT = call("submit_job", run_id="ppo_halfcheetah_s3", overrides={"batch_size": 2048}, reason="OOM")
FINISH = call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom", evidence="OutOfMemoryError",
              action_taken="relaunched", details="halved batch size")


def make(tmp_path, monkeypatch, script):
    monkeypatch.setenv("RUNMEDIC_WORKSPACE", str(tmp_path / "ws"))
    lab.reset_workspace()
    s = Settings()
    s.trace_dir, s.report_dir = tmp_path / "t", tmp_path / "r"
    s.memory_path, s.outbox_dir = tmp_path / "mem.json", tmp_path / "outbox"
    return TestClient(App(s, model=ScriptedModel(script=script)).starlette())


def wait(client, sid, status, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        st = client.get(f"/api/session/{sid}").json()
        if st["status"] == status:
            return st
        time.sleep(0.2)
    raise AssertionError(f"never reached {status}: {st['status']}")


def test_page_and_lab_state(tmp_path, monkeypatch):
    with make(tmp_path, monkeypatch, [[FINISH]]) as c:
        assert "RunMedic" in c.get("/").text
        assert len(c.get("/api/lab").json()["runs"]) == 11


def test_approve_from_browser_submits_job(tmp_path, monkeypatch):
    with make(tmp_path, monkeypatch, [[SUBMIT], [FINISH]]) as c:
        sid = c.post("/api/ask", json={"request": "fix ppo_halfcheetah_s3"}).json()["id"]
        st = wait(c, sid, "waiting_for_you")
        p = st["pending"][0]
        assert p["config_changes"]["batch_size"] == {"from": 4096, "to": 2048}
        assert c.post(f"/api/session/{sid}/approve", json={"decisions": {p["id"]: {"approved": True}}}).json()["ok"]
        st = wait(c, sid, "done")
        assert st["result"]["final_report"]["diagnosis"] == "oom"
        kinds = [e["kind"] for e in st["events"]]
        assert "approval_decision" in kinds and "final_report" in kinds
        assert any(j["overrides"] == {"batch_size": 2048} for j in c.get("/api/lab").json()["queue"])


def test_deny_from_browser_changes_nothing(tmp_path, monkeypatch):
    deny_finish = call("finish_report", run_id="ppo_halfcheetah_s3", diagnosis="oom", evidence="x",
                       action_taken="approval_denied", details="denied")
    with make(tmp_path, monkeypatch, [[SUBMIT], [deny_finish]]) as c:
        sid = c.post("/api/ask", json={"request": "fix it"}).json()["id"]
        p = wait(c, sid, "waiting_for_you")["pending"][0]
        c.post(f"/api/session/{sid}/approve", json={"decisions": {p["id"]: {"approved": False, "comment": "not now"}}})
        wait(c, sid, "done")
        assert all(j["status"] != "PENDING" for j in c.get("/api/lab").json()["queue"])


def test_rejects_empty_and_concurrent_requests(tmp_path, monkeypatch):
    with make(tmp_path, monkeypatch, [[SUBMIT], [FINISH]]) as c:
        assert c.post("/api/ask", json={"request": "  "}).status_code == 400
        c.post("/api/ask", json={"request": "fix ppo_halfcheetah_s3"})
        assert c.post("/api/ask", json={"request": "another"}).status_code == 409
