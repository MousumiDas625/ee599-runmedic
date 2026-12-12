"""Local web interface for RunMedic:  runmedic ui   (then open http://127.0.0.1:8599)

The page shows the simulated lab (runs + job queue), lets you send a request, streams every step the agent
takes (model calls, tool calls, approvals) from its trace, and shows Approve / Deny buttons when the agent
proposes a change. It runs the same agent (runmedic.agent.runner.run_agent) as the CLI and the evaluation;
only the approver is different: it waits for your click instead of a terminal prompt.
Serves on 127.0.0.1 only (not reachable from other machines).
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from runmedic import lab
from runmedic.agent.tracing import new_trace_path
from runmedic.config import ROOT, Settings

STATIC = Path(__file__).parent / "web_static"


class Session:
    """One agent run driven from the browser."""

    def __init__(self, request: str, settings: Settings):
        self.id = uuid.uuid4().hex[:10]
        self.request = request
        self.settings = settings
        self.trace_path = new_trace_path(settings.trace_dir, "ui")
        self.pending: list[dict] | None = None
        self.answer: asyncio.Future | None = None
        self.result: dict | None = None
        self.error: str | None = None
        self.started = time.time()
        self.task: asyncio.Task | None = None

    async def approver(self, proposals: list[dict]) -> dict:
        self.pending = proposals
        self.answer = asyncio.get_running_loop().create_future()
        try:
            return await self.answer
        finally:
            self.pending, self.answer = None, None

    async def run(self, model=None) -> None:
        from runmedic.agent.runner import run_agent
        try:
            self.result = await run_agent(self.request, approver=self.approver, settings=self.settings,
                                          trace_path=self.trace_path, label="ui", model=model)
        except Exception as e:  # shown in the page; the trace has details
            self.error = f"{type(e).__name__}: {e}"

    def events(self) -> list[dict]:
        if not self.trace_path.exists():
            return []
        out = []
        for line in self.trace_path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line still being written
        return out

    def state(self) -> dict:
        status = "error" if self.error else ("done" if self.result else ("waiting_for_you" if self.pending else "running"))
        return {"id": self.id, "request": self.request, "status": status, "elapsed_s": round(time.time() - self.started, 1),
                "pending": self.pending, "events": self.events(), "result": self.result, "error": self.error}


class App:
    def __init__(self, settings: Settings | None = None, model=None):
        self.settings = settings or Settings()
        self.model = model  # tests inject a scripted model; normally None = Ollama
        self.sessions: dict[str, Session] = {}
        lab.ensure_workspace()

    async def index(self, request: Request):
        return FileResponse(STATIC / "index.html")

    async def lab_state(self, request: Request):
        ws = lab.ensure_workspace()
        return JSONResponse({"runs": lab.list_runs(), "queue": json.loads((ws / "cluster.json").read_text())["jobs"],
                             "deleted": json.loads((ws / "cluster.json").read_text())["deleted_runs"],
                             "model": self.settings.model, "workspace": str(ws)})

    async def reset(self, request: Request):
        if any(s.task and not s.task.done() for s in self.sessions.values()):
            return JSONResponse({"error": "a run is in progress"}, status_code=409)
        lab.reset_workspace()
        return JSONResponse({"ok": True})

    async def ask(self, request: Request):
        body = await request.json()
        text = (body.get("request") or "").strip()
        if not text:
            return JSONResponse({"error": "empty request"}, status_code=400)
        if len(text) > 2000:
            return JSONResponse({"error": "request too long"}, status_code=400)
        if any(s.task and not s.task.done() for s in self.sessions.values()):
            return JSONResponse({"error": "a run is already in progress"}, status_code=409)
        s = Session(text, self.settings)
        self.sessions[s.id] = s
        s.task = asyncio.create_task(s.run(self.model))
        return JSONResponse({"id": s.id})

    async def session(self, request: Request):
        s = self.sessions.get(request.path_params["sid"])
        return JSONResponse(s.state()) if s else JSONResponse({"error": "unknown session"}, status_code=404)

    async def approve(self, request: Request):
        s = self.sessions.get(request.path_params["sid"])
        if not s or not s.answer or s.answer.done():
            return JSONResponse({"error": "nothing is waiting for approval"}, status_code=409)
        body = await request.json()
        decisions = body.get("decisions", {})
        ids = {p["id"] for p in s.pending or []}
        answer = {pid: {"approved": bool(d.get("approved")), "comment": str(d.get("comment", ""))[:500]}
                  for pid, d in decisions.items() if pid in ids}
        for pid in ids - set(answer):  # anything not answered is denied
            answer[pid] = {"approved": False, "comment": "no answer"}
        s.answer.set_result(answer)
        return JSONResponse({"ok": True})

    def starlette(self) -> Starlette:
        return Starlette(routes=[
            Route("/", self.index), Route("/api/lab", self.lab_state), Route("/api/reset", self.reset, methods=["POST"]),
            Route("/api/ask", self.ask, methods=["POST"]), Route("/api/session/{sid}", self.session),
            Route("/api/session/{sid}/approve", self.approve, methods=["POST"]),
        ])


def serve(port: int = 8599, open_browser: bool = True) -> None:
    import threading
    import webbrowser

    import uvicorn
    url = f"http://127.0.0.1:{port}"
    print(f"RunMedic UI: {url}   (Ctrl-C to stop)")
    if open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(App().starlette(), host="127.0.0.1", port=port, log_level="warning")
