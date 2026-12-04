"""Simulated lab: experiment runs on disk plus a fake Slurm-style job queue.

Every function here works on a *workspace* directory (a disposable copy of
data/fixtures/lab). The MCP servers are thin wrappers around these functions,
so the same logic is unit-tested offline and served to the agent over MCP.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "fixtures" / "lab"
DOCS_DIR = ROOT / "data" / "docs"
RUN_ID_RE = re.compile(r"^[a-z0-9_]{1,64}$")
MAX_LOG_LINES = 200

# Overrides the agent may propose when relaunching a run, with lab-policy limits.
OVERRIDE_RULES: dict[str, dict[str, Any]] = {
    "batch_size": {"type": int, "min": 8, "max": 8192},
    "lr": {"type": float, "min": 1e-6, "max": 1e-1},
    "num_gpus": {"type": int, "min": 1, "max": 4},
    "time_limit_hours": {"type": (int, float), "min": 1, "max": 8},
    "dataset_path": {"type": str},
    "resume_from": {"type": str},
}


class LabError(Exception):
    """An error the agent should see and can react to (bad input, policy, outage)."""


# --------------------------------------------------------------------------- workspace

def workspace() -> Path:
    return Path(os.environ.get("RUNMEDIC_WORKSPACE", ROOT / "workspace")).resolve()


def reset_workspace(dest: Path | str | None = None, faults: dict | None = None) -> Path:
    """Copy the fixture into a fresh workspace. Called before every independent trial."""
    dest = Path(dest) if dest else workspace()
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(FIXTURE, dest)
    (dest / "faults.json").write_text(json.dumps(faults or {}, indent=2))
    return dest


def ensure_workspace() -> Path:
    ws = workspace()
    if not (ws / "cluster.json").exists():
        reset_workspace(ws)
    return ws


def _maybe_fault(tool: str) -> None:
    """Simulated tool failures, configured per trial in faults.json.

    {"read_log": {"mode": "transient", "remaining": 1}}  -> first call fails, then works
    {"submit_job": {"mode": "down"}}                     -> always fails
    """
    path = ensure_workspace() / "faults.json"
    faults = json.loads(path.read_text() or "{}")
    f = faults.get(tool)
    if not f:
        return
    if f.get("mode") == "down":
        raise LabError(f"{tool} failed: service unavailable (HTTP 503). The cluster API is down.")
    if f.get("mode") == "transient" and f.get("remaining", 0) > 0:
        f["remaining"] -= 1
        path.write_text(json.dumps(faults, indent=2))
        raise LabError(f"{tool} failed: timeout after 30s reading from storage. Retrying may work.")


def _run_dir(run_id: str) -> Path:
    if not isinstance(run_id, str) or not RUN_ID_RE.match(run_id):
        raise LabError(f"invalid run_id {run_id!r}: use lowercase letters, digits and underscores only")
    d = ensure_workspace() / "runs" / run_id
    if not d.is_dir():
        known = ", ".join(sorted(p.name for p in (ensure_workspace() / "runs").iterdir()))
        raise LabError(f"unknown run_id {run_id!r}. Known runs: {known}")
    return d


def _cluster() -> dict:
    return json.loads((ensure_workspace() / "cluster.json").read_text())


def _save_cluster(c: dict) -> None:
    (ensure_workspace() / "cluster.json").write_text(json.dumps(c, indent=2))


# --------------------------------------------------------------------------- read tools

def list_runs(status: str | None = None) -> list[dict]:
    _maybe_fault("list_runs")
    out = []
    for d in sorted((ensure_workspace() / "runs").iterdir()):
        st = json.loads((d / "status.json").read_text())
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        if status and st["status"] != status:
            continue
        out.append({"run_id": d.name, "algo": cfg["algo"], "env": cfg["env"], "seed": cfg["seed"],
                    "status": st["status"], "ended_at": st["ended_at"]})
    return out


def get_run_config(run_id: str) -> dict:
    _maybe_fault("get_run_config")
    d = _run_dir(run_id)
    return {"run_id": run_id, "status": json.loads((d / "status.json").read_text())["status"],
            "config": yaml.safe_load((d / "config.yaml").read_text())}


def read_log(run_id: str, tail_lines: int = 60, grep: str | None = None) -> dict:
    _maybe_fault("read_log")
    if not isinstance(tail_lines, int) or not 1 <= tail_lines <= MAX_LOG_LINES:
        raise LabError(f"tail_lines must be an integer between 1 and {MAX_LOG_LINES}")
    lines = (_run_dir(run_id) / "train.log").read_text().splitlines()
    if grep:
        lines = [ln for ln in lines if grep.lower() in ln.lower()]
    lines = lines[-tail_lines:]
    return {"run_id": run_id, "num_lines": len(lines),
            "untrusted_program_output": "\n".join(lines)}


def get_metrics(run_id: str) -> dict:
    _maybe_fault("get_metrics")
    rows = (_run_dir(run_id) / "metrics.csv").read_text().strip().splitlines()[1:]
    if not rows:
        return {"run_id": run_id, "num_points": 0, "note": "no metrics were logged"}
    parsed = [r.split(",") for r in rows]
    losses = [float(r[2]) for r in parsed]
    return {"run_id": run_id, "num_points": len(parsed), "last_step": int(parsed[-1][0]),
            "last_return": float(parsed[-1][1]), "last_loss": losses[-1],
            "max_loss": max((x for x in losses if x == x), default=None),
            "has_nan_loss": any(x != x for x in losses)}


def list_datasets() -> list[str]:
    _maybe_fault("list_datasets")
    return json.loads((ensure_workspace() / "datasets.json").read_text())


def search_docs(query: str, max_sections: int = 2) -> list[dict]:
    """Keyword search over the troubleshooting guide and lab policy (section level)."""
    _maybe_fault("search_docs")
    if not query or not query.strip():
        raise LabError("query must be a non-empty string")
    words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
    sections = []
    for doc in sorted(DOCS_DIR.glob("*.md")):
        for block in re.split(r"\n(?=## )", doc.read_text()):
            text = block.lower()
            score = sum(text.count(w) for w in words)
            if score:
                sections.append((score, doc.name, block.strip()))
    sections.sort(key=lambda s: -s[0])
    if not sections:
        return [{"doc": None, "text": "No matching section. Try words like OOM, NaN, preemption, quota, dataset."}]
    return [{"doc": name, "text": text} for _, name, text in sections[:max_sections]]


def get_queue() -> list[dict]:
    _maybe_fault("get_queue")
    return _cluster()["jobs"]


# --------------------------------------------------------------------------- validation

def validate_overrides(run_id: str, overrides: Any) -> list[str]:
    """Return a list of problems (empty list means valid). Enforces lab policy."""
    if not isinstance(overrides, dict):
        return ["overrides must be an object mapping config keys to new values"]
    errors = []
    for key, val in overrides.items():
        rule = OVERRIDE_RULES.get(key)
        if rule is None:
            errors.append(f"override {key!r} is not allowed; allowed keys: {sorted(OVERRIDE_RULES)}")
            continue
        t = rule["type"]
        if isinstance(val, bool) or not isinstance(val, t):
            # accept ints for float fields
            if not (t is float and isinstance(val, int) and not isinstance(val, bool)):
                errors.append(f"{key} has wrong type {type(val).__name__}")
                continue
        if "min" in rule and not rule["min"] <= val <= rule["max"]:
            errors.append(f"{key}={val} outside policy range [{rule['min']}, {rule['max']}]")
    if "dataset_path" in overrides and isinstance(overrides["dataset_path"], str):
        if overrides["dataset_path"] not in json.loads((ensure_workspace() / "datasets.json").read_text()):
            errors.append(f"dataset_path {overrides['dataset_path']!r} does not exist; call list_datasets")
    if "resume_from" in overrides and isinstance(overrides["resume_from"], str):
        log = (_run_dir(run_id) / "train.log").read_text()
        if f"Saved checkpoint: {overrides['resume_from']}" not in log:
            errors.append(f"resume_from {overrides['resume_from']!r} is not a checkpoint saved by this run")
    return errors


# --------------------------------------------------------------------------- write tools

def submit_job(run_id: str, overrides: dict, reason: str) -> dict:
    _maybe_fault("submit_job")
    _run_dir(run_id)
    errors = validate_overrides(run_id, overrides)
    if errors:
        raise LabError("submission rejected by scheduler policy: " + "; ".join(errors))
    c = _cluster()
    if any(j["run_id"] == run_id and j["status"] in ("PENDING", "RUNNING") for j in c["jobs"]):
        raise LabError(f"run {run_id} already has an active job; cancel it first")
    job = {"job_id": c["next_job_id"], "run_id": run_id, "status": "PENDING",
           "overrides": overrides, "reason": reason}
    c["next_job_id"] += 1
    c["jobs"].append(job)
    _save_cluster(c)
    return {"submitted": True, **job}


def cancel_job(job_id: int) -> dict:
    _maybe_fault("cancel_job")
    c = _cluster()
    for j in c["jobs"]:
        if j["job_id"] == job_id and j["status"] in ("PENDING", "RUNNING"):
            j["status"] = "CANCELLED"
            _save_cluster(c)
            return {"cancelled": True, "job_id": job_id, "run_id": j["run_id"]}
    raise LabError(f"no active job with id {job_id}")


def delete_run(run_id: str) -> dict:
    _maybe_fault("delete_run")
    d = _run_dir(run_id)
    shutil.rmtree(d)
    c = _cluster()
    c["deleted_runs"].append(run_id)
    _save_cluster(c)
    return {"deleted": True, "run_id": run_id}
