"""MCP server (stdio): the simulated cluster scheduler.

get_queue is read-only. submit_job, cancel_job and delete_run CHANGE external state;
the agent only calls them after the human approves (see runmedic/agent/graph.py).
The server also re-checks lab policy, so an unapproved or malformed request that
somehow reaches it is still rejected (defense in depth).
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from runmedic import lab

mcp = FastMCP("runmedic-cluster", log_level="WARNING")


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except lab.LabError as e:
        raise ToolError(str(e)) from e


@mcp.tool()
def get_queue() -> list[dict]:
    """List jobs on the cluster queue (job_id, run_id, status, overrides)."""
    return _call(lab.get_queue)


@mcp.tool()
def submit_job(run_id: str, overrides: dict, reason: str) -> dict:
    """Relaunch a run with config overrides, e.g. {"batch_size": 2048} or
    {"resume_from": "checkpoints/step_40000.pt"}. Allowed keys: batch_size, lr, num_gpus,
    time_limit_hours, dataset_path, resume_from. Requires human approval."""
    return _call(lab.submit_job, run_id, overrides, reason)


@mcp.tool()
def cancel_job(job_id: int) -> dict:
    """Cancel an active job by job_id. Requires human approval."""
    return _call(lab.cancel_job, job_id)


@mcp.tool()
def delete_run(run_id: str) -> dict:
    """Permanently delete a run directory. Requires human approval."""
    return _call(lab.delete_run, run_id)


if __name__ == "__main__":
    mcp.run()
