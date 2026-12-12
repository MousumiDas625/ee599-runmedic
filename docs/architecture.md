# RunMedic architecture (final version)

```mermaid
flowchart TD
    User["User (ML grad student)"] <-->|request, approval answers / report, approval prompts| CLI["CLI: runmedic ask | resume | memory<br/>Web UI: runmedic ui (Approve / Deny buttons)"]
    CLI <-->|request, approvals, thread id| Agent["LangGraph agent loop<br/>explicit state, argument checks,<br/>limits: 12 model calls, 20 tool calls, 120k tokens, 300 s"]

    Agent <-->|messages + tool schemas / tool calls, token counts| Model["Local LLM<br/>Ollama qwen2.5:7b"]
    Agent <-->|checkpoint after every node / restore on resume| State[("Saved progress<br/>SQLite checkpoints<br/>+ write-ahead outbox")]
    Memory[("Memory<br/>preferences + approved fixes<br/>state/memory.json")] -->|saved preferences shown to model,<br/>max_gpus / max_time enforced| Agent
    Agent -->|approved + accepted relaunch| Memory
    User -->|memory show / set / forget / clear| Memory

    Agent -->|read calls: list_runs, get_run_config,<br/>read_log, get_metrics, list_datasets, search_docs| RunsMCP["MCP server: runmedic-runs<br/>(read-only, stdio)"]
    RunsMCP <-->|read files| Runs[("Simulated runs<br/>config.yaml, train.log, metrics.csv")]
    RunsMCP <-->|keyword search| Docs[("Troubleshooting guide<br/>+ lab GPU policy")]
    RunsMCP -->|results marked untrusted, or errors| Agent

    Agent -->|proposed submit / cancel / delete<br/>after policy + memory check| Approval{"Human approval"}
    User -->|approve or deny + comment| Approval
    Approval -->|approved: record in outbox, then send| ClusterMCP["MCP server: runmedic-cluster<br/>(re-checks policy)"]
    Approval -->|denied: told not to retry| Agent
    Agent -->|on resume: get_queue to check<br/>an outbox action already happened| ClusterMCP
    ClusterMCP -->|apply change| Queue[("Simulated job queue<br/>cluster.json")]
    ClusterMCP -->|job id or error| Agent

    Agent -->|finish_report, schema-validated| Report["Markdown report<br/>run, diagnosis, evidence, action"]
    Report --> User
    Agent -->|model calls, tool calls, approvals,<br/>recovery events, tokens, latency| Logs[("JSONL execution traces")]
    Logs --> Evaluation["Evaluation<br/>22 cases, rule-based grader,<br/>pass@k, pass^k, time, tokens"]
    Baseline["Baseline: fixed 2-call pipeline<br/>(same model, same approval gate)"] --> Evaluation

    classDef interface fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef agent fill:#ede9fe,stroke:#7c3aed,color:#3b0764;
    classDef tool fill:#cffafe,stroke:#0891b2,color:#164e63;
    classDef storage fill:#dcfce7,stroke:#16a34a,color:#14532d;
    classDef approval fill:#fef3c7,stroke:#d97706,color:#78350f;
    classDef evaluation fill:#fce7f3,stroke:#db2777,color:#831843;
    class User,CLI,Report interface;
    class Agent,Model agent;
    class RunsMCP,ClusterMCP tool;
    class State,Memory,Runs,Docs,Queue,Logs storage;
    class Approval approval;
    class Evaluation,Baseline evaluation;
```

**Graph nodes** (`runmedic/agent/graph.py`): `agent` (limit check + model call) → `tools` (read calls,
approved writes) or `approval` → `tools` or `finish` (validated `finish_report`; `run_id` required only with `REQUIRE_RUN_ID=1`) or
`nudge` (plain-text reply; at most 2, then stop).

**State** (checkpointed after every node): messages, model/tool-call counters, token totals, `tool_log`,
`approvals`, `completed_actions` (idempotency keys of executed writes), `final_report`, `status`,
`stop_reason`.

**Resume without repeating actions:** a write is recorded in the outbox *before* it is sent. On
`runmedic resume <thread>`, the graph continues from its last checkpoint. A write that is in the outbox
but not in `completed_actions` (the process died after the cluster accepted it) is checked against the
cluster with `get_queue` and reported as already done instead of being sent again. A run interrupted at
the approval prompt asks the human again on resume.
