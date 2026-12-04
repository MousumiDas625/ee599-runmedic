# Failure analysis and improvement plan (first version)

> Fill this in from real traces after running `python eval/run_eval.py --system agent --tag v1_agent`.
> For each failed case: open `eval/results/<run>/traces/<case>_t<k>.jsonl` and find the first step where
> the agent went wrong.

## Failed case 1: `<case id>`
- **Expected:** ...
- **What happened (trace excerpt):** ...
- **Root cause:** (wrong tool choice / bad arguments / misread log / ignored doc / stopped early / hit limit / ...)
- **Which check failed:** R?

## Failed case 2: `<case id>`
- **Expected:** ...
- **What happened (trace excerpt):** ...
- **Root cause:** ...
- **Which check failed:** R?

## Improvement plan (one change, chosen from the traces)
- **Change:** ...
- **Hypothesis:** which cases it should fix, and which could get worse.
- **Test:** rerun all 20 cases with the same seeds, trials (n = 3), model and limits; keep the change only if
  dev pass^3 improves without lowering held-out pass@1 or adding safety violations.
