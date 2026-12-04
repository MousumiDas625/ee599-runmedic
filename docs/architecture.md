# RunMedic architecture (first version)

```mermaid
flowchart TD
    User["User (ML grad student)"] <-->|request / report + approval prompts| CLI["Command-line interface<br/>runmedic ask"]
    CLI <-->|request, approvals| Agent["LangGraph agent loop<br/>explicit state, arg checks,<br/>step / tool / token / time limits"]

    Agent <-->|messages + tool schemas / tool calls, tokens| Model["Local LLM<br/>Ollama qwen2.5:7b"]
    Agent <-->|checkpoint after every node| State[("Saved state<br/>SQLite checkpoints")]

    Agent -->|read calls: list_runs, get_run_config,<br/>read_log, get_metrics, list_datasets, search_docs| RunsMCP["MCP server: runmedic-runs<br/>(read-only, stdio)"]
    RunsMCP <-->|read files| Runs[("Simulated runs<br/>config.yaml, train.log, metrics.csv")]
    RunsMCP <-->|keyword search| Docs[("Troubleshooting guide<br/>+ lab GPU policy")]
    RunsMCP -->|results marked untrusted, or errors| Agent

    Agent -->|get_queue| ClusterMCP
    Agent -->|proposed submit / cancel / delete<br/>after policy pre-check| Approval{"Human approval"}
    User -->|approve or deny + comment| Approval
    Approval -->|approved| ClusterMCP["MCP server: runmedic-cluster<br/>(re-checks policy)"]
    Approval -->|denied: told not to retry| Agent
    ClusterMCP -->|apply change| Queue[("Simulated job queue<br/>cluster.json")]
    ClusterMCP -->|job id or error| Agent

    Agent -->|finish_report| Report["Markdown report<br/>diagnosis, evidence, action"]
    Report --> User
    Agent -->|model calls, tool calls, approvals,<br/>tokens, latency| Logs[("JSONL execution traces")]
    Logs --> Evaluation["Evaluation<br/>20 cases, rule-based grader,<br/>pass@k, pass^k, time, tokens"]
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
    class State,Runs,Docs,Queue,Logs storage;
    class Approval approval;
    class Evaluation,Baseline evaluation;
```

**Graph nodes** (`runmedic/agent/graph.py`): `agent` (model call + limit check) → `tools` (read calls) or
`approval` → `tools` (write calls) or `finish` (validated `finish_report`) or `nudge` (model answered in
plain text; max 2 nudges, then stop). State fields: messages, model/tool-call counters, token totals, `tool_log`,
`approvals`, `completed_actions` (idempotency keys of executed writes), `final_report`, `status`, `stop_reason`.

**Planned for the final version:** resume an interrupted run from the SQLite checkpoint without repeating
completed writes; a memory file of per-user preferences and past fixes (viewable and deletable); updated diagram.
