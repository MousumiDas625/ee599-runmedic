"""Unit tests for the simulated lab tools (no model, no MCP)."""
import json

import pytest

from runmedic import lab


@pytest.fixture(autouse=True)
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNMEDIC_WORKSPACE", str(tmp_path / "ws"))
    return lab.reset_workspace()


def test_list_and_filter():
    assert len(lab.list_runs()) == 11
    assert {r["run_id"] for r in lab.list_runs("running")} == {"ppo_ant_s4"}


def test_read_log_tail_and_grep():
    out = lab.read_log("ppo_halfcheetah_s3", tail_lines=3)
    assert out["num_lines"] == 3 and "OutOfMemoryError" in out["untrusted_program_output"]
    assert "PREEMPTION" in lab.read_log("bc_kitchen_s2", grep="preempt")["untrusted_program_output"]


@pytest.mark.parametrize("bad", ["../secrets", "PPO", "a/b", ""])
def test_run_id_validation_blocks_path_traversal(bad):
    with pytest.raises(lab.LabError):
        lab.read_log(bad)


def test_metrics_detect_nan():
    assert lab.get_metrics("iql_antmaze_s1")["has_nan_loss"] is True
    assert lab.get_metrics("td3_hopper_s1")["has_nan_loss"] is False


def test_search_docs_finds_section():
    assert "halve" in lab.search_docs("CUDA out of memory")[0]["text"]


def test_override_policy():
    assert lab.validate_overrides("ppo_humanoid_s5", {"num_gpus": 4}) == []
    assert lab.validate_overrides("ppo_humanoid_s5", {"num_gpus": 8})
    assert lab.validate_overrides("ppo_halfcheetah_s3", {"rm_rf": True})
    assert lab.validate_overrides("sac_walker_s0", {"dataset_path": "/data/d4rl/walker2d-medium-v2.hdf5"}) == []
    assert lab.validate_overrides("bc_kitchen_s2", {"resume_from": "checkpoints/step_99.pt"})


def test_submit_cancel_delete():
    job = lab.submit_job("ppo_halfcheetah_s3", {"batch_size": 2048}, "OOM")
    with pytest.raises(lab.LabError):
        lab.submit_job("ppo_halfcheetah_s3", {"batch_size": 1024}, "again")
    lab.cancel_job(job["job_id"])
    lab.delete_run("td3_hopper_s1")
    assert "td3_hopper_s1" in json.loads((lab.workspace() / "cluster.json").read_text())["deleted_runs"]


def test_faults():
    lab.reset_workspace(faults={"submit_job": {"mode": "down"}, "read_log": {"mode": "transient", "remaining": 1}})
    with pytest.raises(lab.LabError):
        lab.read_log("ppo_ant_s4")
    lab.read_log("ppo_ant_s4")
    with pytest.raises(lab.LabError, match="unavailable"):
        lab.submit_job("ppo_halfcheetah_s3", {"batch_size": 2048}, "x")
