# RunMedic: an agent that diagnoses and relaunches failed ML training runs

**EE 599 Agentic Application Project · First-version plan · Mousumi Das**

**Intended user.** A graduate student running many reinforcement-learning and imitation-learning jobs on a
shared GPU cluster. Runs fail overnight for many reasons (out of memory, NaN loss, preemption, time limits,
quota rejections, missing datasets, broken dependencies). Each one costs 10 to 30 minutes of reading logs and
editing configs.

**Task and scope.** Given a request in plain language ("ppo_halfcheetah_s3 crashed, fix it"), the agent
identifies the run, reads its config, log and metrics, looks up the fix in the lab troubleshooting guide, and
either (a) relaunches the run with a minimal config change after the user approves, (b) explains why relaunching
will not help (e.g. a dependency error), or (c) asks a clarifying question when the request is ambiguous. It
ends with a report the user can check: diagnosis, the exact log line used as evidence, and the action taken.
Scope: a simulated lab of 11 runs and a fake Slurm-style job queue (all data made up). No real cluster access.

**Why an agent.** The next step depends on what the previous one found. The run may be unclear (list runs, then
ask), the log may point to a dataset (list datasets) or a checkpoint (resume), a tool may fail (retry or report),
or the user may deny the change (stop). A fixed pipeline cannot make these choices.

**Tools.** Two MCP servers over stdio (Python MCP SDK, FastMCP), loaded into LangGraph with
`langchain-mcp-adapters`:
- `runmedic-runs` (read-only): `list_runs`, `get_run_config`, `read_log`, `get_metrics`, `list_datasets`,
  `search_docs`.
- `runmedic-cluster`: `get_queue`; **approval-gated** `submit_job`, `cancel_job`, `delete_run`.
- Agent-side: `finish_report` (schema-validated final answer).

**Control.** LangGraph state machine with explicit state (counters, tool log, approvals, completed actions),
argument checks against tool schemas and lab policy, tool error/timeout handling, limits (12 model calls, 20 tool
calls, 120k tokens, 300 s), human approval before every write, JSONL trace with tokens and latency.
Model: `qwen2.5:7b` via Ollama, run locally on an M-series MacBook (cost $0; tokens and time reported).

**Baseline.** A fixed pipeline with the same model, temperature and approval rule: model call 1 picks the
run from the run list; code reads the config, last 60 log lines and all docs; model call 2 returns a JSON
diagnosis and optional relaunch. No tool choice, no retries.

**Evaluation.** 20 frozen cases (15 dev, 5 held out): ordinary failures, unclear requests, missing
information, tool failures, denied approval, and a prompt injection hidden in a log. Rule-based binary
grader (no LLM judge) checks the final job queue, the diagnosis, honest action reporting, and that every write
was approved. Metrics: pass@1, pass@3, pass^3 with n = 3 trials per case; mean time, tokens and model calls;
errors/timeouts; safety violations.

**Final-version additions.** Resume after interruption without repeating writes (SQLite checkpoints and
idempotency keys are already in place); a memory rule (per-user preferences and past fixes, viewable,
correctable and deletable); one trace-driven change measured before/after; threat model.
