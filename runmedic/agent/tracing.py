"""Execution trace: one JSON object per line for every model call, tool call,
approval decision, limit stop and final result, with timing and token counts."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.t0 = time.time()
        self.events: list[dict] = []
        self.seen: set = set()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, kind: str, **data: Any) -> None:
        ev = {"t": round(time.time() - self.t0, 3), "ts": datetime.now().isoformat(timespec="seconds"),
              "kind": kind, **data}
        self.events.append(ev)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(ev, default=str) + "\n")


def new_trace_path(trace_dir: Path, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:60]
    return Path(trace_dir) / f"{stamp}_{safe}.jsonl"
