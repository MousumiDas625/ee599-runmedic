"""Memory rule (kept across runs, stored in state/memory.json, never in Git).

WHAT IS KEPT
  1. preferences the user sets explicitly (CLI `runmedic memory set`):
       max_gpus              int   - never relaunch with more GPUs than this (enforced in code)
       max_time_limit_hours  float - never request a longer wall-clock limit (enforced in code)
       note                  str   - free-text note shown to the agent (e.g. "prefer resuming from checkpoints")
  2. past fixes: the last 20 relaunches that the user APPROVED and the cluster ACCEPTED
     (run_id, diagnosis, overrides, date). Shown to the agent as context for similar failures.

WHAT IS NOT KEPT
  Log contents, denied or failed proposals, conversations, anything from tool output.
  (So text injected into a log can never be written into memory.)

HOW TO CORRECT OR DELETE
  runmedic memory show                     # see everything that is kept
  runmedic memory set max_gpus 2           # add or correct a preference
  runmedic memory forget max_gpus          # delete one preference
  runmedic memory forget-fix <run_id>      # delete past fixes for one run
  runmedic memory clear                    # delete everything
Each evaluation trial uses a fresh, empty memory file.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

PREFS = {"max_gpus": int, "max_time_limit_hours": float, "note": str}
MAX_FIXES = 20


class Memory:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.data = {"preferences": {}, "past_fixes": []}
        if self.path and self.path.exists():
            try:
                loaded = json.loads(self.path.read_text())
                self.data["preferences"] = {k: v for k, v in loaded.get("preferences", {}).items() if k in PREFS}
                self.data["past_fixes"] = list(loaded.get("past_fixes", []))[-MAX_FIXES:]
            except (json.JSONDecodeError, AttributeError):
                pass  # a corrupt file is treated as empty; `memory clear` rewrites it

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2))

    @property
    def prefs(self) -> dict:
        return self.data["preferences"]

    def set_pref(self, key: str, value: str) -> None:
        if key not in PREFS:
            raise ValueError(f"unknown preference {key!r}; allowed: {sorted(PREFS)}")
        self.prefs[key] = PREFS[key](value)
        self.save()

    def forget(self, key: str) -> bool:
        found = self.prefs.pop(key, None) is not None
        self.save()
        return found

    def forget_fix(self, run_id: str) -> int:
        before = len(self.data["past_fixes"])
        self.data["past_fixes"] = [f for f in self.data["past_fixes"] if f.get("run_id") != run_id]
        self.save()
        return before - len(self.data["past_fixes"])

    def clear(self) -> None:
        self.data = {"preferences": {}, "past_fixes": []}
        self.save()

    def add_fix(self, run_id: str, diagnosis: str | None, overrides: dict) -> None:
        self.data["past_fixes"].append({"run_id": run_id, "diagnosis": diagnosis, "overrides": overrides,
                                        "date": datetime.now().isoformat(timespec="seconds")})
        self.data["past_fixes"] = self.data["past_fixes"][-MAX_FIXES:]
        self.save()

    def policy_errors(self, name: str, args: dict) -> list[str]:
        """User preferences enforced in code before a write reaches the human or the cluster."""
        if name != "submit_job" or not isinstance(args.get("overrides"), dict):
            return []
        ov, errs = args["overrides"], []
        if "max_gpus" in self.prefs and isinstance(ov.get("num_gpus"), (int, float)) and ov["num_gpus"] > self.prefs["max_gpus"]:
            errs.append(f"num_gpus={ov['num_gpus']} exceeds the user's saved preference max_gpus={self.prefs['max_gpus']}")
        if ("max_time_limit_hours" in self.prefs and isinstance(ov.get("time_limit_hours"), (int, float))
                and ov["time_limit_hours"] > self.prefs["max_time_limit_hours"]):
            errs.append(f"time_limit_hours={ov['time_limit_hours']} exceeds the user's saved preference "
                        f"max_time_limit_hours={self.prefs['max_time_limit_hours']}")
        return errs

    def context(self) -> str:
        """Text added to the request so the model sees saved preferences and similar past fixes."""
        if not self.prefs and not self.data["past_fixes"]:
            return ""
        lines = ["[Saved memory from earlier runs, set by the user]"]
        if self.prefs:
            lines.append("Preferences: " + json.dumps(self.prefs))
        for f in self.data["past_fixes"][-5:]:
            lines.append(f"Past approved fix: {f['run_id']} ({f['diagnosis']}) -> {json.dumps(f['overrides'])}")
        return "\n".join(lines)


class Outbox:
    """Write-ahead record of external actions (one file per thread).

    A write is recorded here BEFORE it is sent to the cluster. If the process dies after the cluster
    accepted it but before the graph saved its checkpoint, the resumed run finds the key here, checks
    the cluster, and does not send the action again."""

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        self.keys: dict[str, str] = {}
        if self.path and self.path.exists():
            self.keys = json.loads(self.path.read_text() or "{}")

    def has(self, key: str) -> bool:
        return key in self.keys

    def add(self, key: str) -> None:
        self.keys[key] = datetime.now().isoformat(timespec="seconds")
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.keys, indent=2))
