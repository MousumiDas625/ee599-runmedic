"""Settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _env(name: str, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


@dataclass
class Settings:
    # Model
    model: str = field(default_factory=lambda: _env("OLLAMA_MODEL", "qwen2.5:7b"))
    ollama_base_url: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://localhost:11434"))
    temperature: float = field(default_factory=lambda: _env("TEMPERATURE", 0.2, float))
    num_ctx: int = field(default_factory=lambda: _env("NUM_CTX", 16384, int))
    # Trace-driven change (tested; undone by the pre-set keep/undo rule). 1 = run_id required in the report.
    require_run_id: bool = field(default_factory=lambda: _env("REQUIRE_RUN_ID", "0") == "1")
    # Limits: the agent stops when any of these is reached
    max_model_calls: int = field(default_factory=lambda: _env("MAX_MODEL_CALLS", 12, int))
    max_tool_calls: int = field(default_factory=lambda: _env("MAX_TOOL_CALLS", 20, int))
    max_total_tokens: int = field(default_factory=lambda: _env("MAX_TOTAL_TOKENS", 120000, int))
    max_seconds: float = field(default_factory=lambda: _env("MAX_SECONDS", 300, float))
    tool_timeout_s: float = field(default_factory=lambda: _env("TOOL_TIMEOUT_S", 30, float))
    # Cost accounting. Local Ollama costs $0; set these to compare with a hosted price.
    usd_per_1m_input: float = field(default_factory=lambda: _env("USD_PER_1M_INPUT", 0.0, float))
    usd_per_1m_output: float = field(default_factory=lambda: _env("USD_PER_1M_OUTPUT", 0.0, float))
    # Paths
    trace_dir: Path = field(default_factory=lambda: Path(_env("TRACE_DIR", str(ROOT / "traces"))))
    report_dir: Path = field(default_factory=lambda: Path(_env("REPORT_DIR", str(ROOT / "reports"))))
    memory_path: Path = field(default_factory=lambda: Path(_env("MEMORY_PATH", str(ROOT / "state" / "memory.json"))))
    outbox_dir: Path = field(default_factory=lambda: Path(_env("OUTBOX_DIR", str(ROOT / "state" / "outbox"))))
    checkpoint_db: Path = field(default_factory=lambda: Path(_env("CHECKPOINT_DB", str(ROOT / "state" / "checkpoints.sqlite"))))

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return tokens_in / 1e6 * self.usd_per_1m_input + tokens_out / 1e6 * self.usd_per_1m_output
