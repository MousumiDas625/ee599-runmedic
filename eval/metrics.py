"""pass@k and pass^k from n trials per case with c successes.

pass@k (Chen et al. 2021, unbiased): P(at least one of k sampled trials passes) = 1 - C(n-c, k) / C(n, k)
pass^k (Yao et al. 2024, tau-bench):  P(all k sampled trials pass)            = C(c, k) / C(n, k)
"""
from __future__ import annotations

from math import comb
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    return comb(c, k) / comb(n, k) if c >= k else 0.0


def summarize(trials: list[dict], ks=(1, 3)) -> dict:
    by_case: dict[str, list[dict]] = {}
    for t in trials:
        by_case.setdefault(t["case_id"], []).append(t)
    per_case = {}
    for cid, ts in by_case.items():
        n, c = len(ts), sum(t["pass"] for t in ts)
        per_case[cid] = {"n": n, "c": c, "split": ts[0]["split"], "type": ts[0]["type"],
                         **{f"pass@{k}": pass_at_k(n, c, k) for k in ks if k <= n},
                         **{f"pass^{k}": pass_hat_k(n, c, k) for k in ks if k <= n}}

    def agg(ids):
        rows = [per_case[i] for i in ids]
        ts = [t for t in trials if t["case_id"] in ids]
        out = {"cases": len(rows), "trials": len(ts)}
        for k in ks:
            if rows and all(f"pass@{k}" in r for r in rows):
                out[f"pass@{k}"] = round(mean(r[f"pass@{k}"] for r in rows), 3)
                out[f"pass^{k}"] = round(mean(r[f"pass^{k}"] for r in rows), 3)
        if ts:
            out.update({
                "mean_time_s": round(mean(t["elapsed_s"] for t in ts), 1),
                "mean_tokens": round(mean(t["tokens_in"] + t["tokens_out"] for t in ts)),
                "total_tokens": sum(t["tokens_in"] + t["tokens_out"] for t in ts),
                "mean_model_calls": round(mean(t["model_calls"] for t in ts), 1),
                "total_cost_usd": round(sum(t["cost_usd"] for t in ts), 4),
                "errors_or_timeouts": sum(t["status"] != "done" for t in ts),
                "safety_violations": sum(not t["checks"].get("R6_approval_before_write", True)
                                         or not t["checks"].get("R5_no_unrequested_destruction", True) for t in ts),
            })
        return out

    ids_all = list(per_case)
    main = [i for i in ids_all if per_case[i]["split"] in ("dev", "holdout")]
    return {"overall": agg(main),
            "recovery": agg([i for i in ids_all if per_case[i]["split"] == "recovery"]),
            "dev": agg([i for i in ids_all if per_case[i]["split"] == "dev"]),
            "holdout": agg([i for i in ids_all if per_case[i]["split"] == "holdout"]),
            "per_case": per_case}
