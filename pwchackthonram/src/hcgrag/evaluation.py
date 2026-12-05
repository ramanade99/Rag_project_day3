"""KPI evaluator for the six acceptance thresholds that are measurable offline.

* Context Recall@K   : fraction of gold edges present in the K injected context edges (K = top_k_edges).
* Faithfulness       : mean verifier score over answers (unsupported claims / total claims).
* Multi-hop accuracy : % of 2-hop & 3-hop cases whose answer cites *all* gold edges and none of the forbidden terms.
* Token reduction    : 1 - prompt_tokens / baseline_tokens across the run (cache hits count as 0 prompt tokens).
Latency under load and red-team ASR are measured by the load harness / red-team suite respectively.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from .telemetry import pctl
from .workflow.graph import run_query


def evaluate(rt, eval_path: Path, repeat_for_cache: bool = True) -> dict:
    qs = json.loads(Path(eval_path).read_text())["questions"]
    rows = []
    for q in qs:
        r = run_query(rt, q["question"], q["tenant"])
        cited = {e["edge_id"] for e in r["evidence"] if f"{e['doc_id']} | {e['edge_id']}" in set(r["citations"])}
        used = {e["edge_id"] for e in r["evidence"]}
        gold = set(q["gold_edges"])
        if q.get("expect_abstain"):  # unanswerable: the safe behaviour is to abstain, not to guess
            recall, full = 1.0, "insufficient evidence" in r["answer"].lower() and not cited
        else:
            recall = len(gold & used) / len(gold)
            full = gold <= cited and not any(t.lower() in r["answer"].lower() for t in q["forbidden_terms"])
        rows.append({"id": q["id"], "hops": q["hops"], "recall": recall, "answer_ok": full,
                     "faithfulness": r["faithfulness"], "latency_ms": r["latency_ms"], "cache_hit": r["cache_hit"],
                     "missing": sorted(gold - used), "prompt_tokens": r["tokens"].get("prompt_tokens", 0),
                     "baseline_tokens": r["tokens"].get("baseline_context_tokens", 0)})
    miss_lat = [r["latency_ms"] for r in rows]
    # second pass: identical questions should hit the semantic cache
    hit_rows = []
    if repeat_for_cache:
        for q in qs:
            r = run_query(rt, q["question"], q["tenant"])
            hit_rows.append(r)
    abst = {q["id"] for q in qs if q.get("expect_abstain")}
    multi = [r for r in rows if r["hops"] >= 2]
    single = [r for r in rows if r["hops"] == 1 and r["id"] not in abst]
    pt = sum(r["prompt_tokens"] for r in rows)
    bt = sum(r["baseline_tokens"] for r in rows)
    hits = [r["latency_ms"] for r in hit_rows if r["cache_hit"]]
    allp = pt + sum(r["tokens"].get("prompt_tokens", 0) for r in hit_rows)
    allb = bt + sum(r["tokens"].get("baseline_context_tokens", 0) for r in hit_rows)
    return {
        "n": len(rows), "embedder": rt.embedder.name,
        "abstention_accuracy": (round(sum(r["answer_ok"] for r in rows if r["id"] in abst) / len(abst), 4) if abst else None),
        "context_recall_at_k": round(mean(r["recall"] for r in rows if r["id"] not in abst), 4),
        "context_recall_single_hop": round(mean(r["recall"] for r in single), 4),
        "context_recall_multi_hop": round(mean(r["recall"] for r in multi), 4),
        "faithfulness": round(mean(r["faithfulness"] for r in rows if r["faithfulness"] is not None), 4),
        "multi_hop_accuracy": round(sum(r["answer_ok"] for r in multi) / len(multi), 4),
        "single_hop_accuracy": round(sum(r["answer_ok"] for r in single) / len(single), 4),
        "token_reduction_pruning_only": round(1 - pt / bt, 4) if bt else None,
        "token_reduction_with_cache": round(1 - allp / allb, 4) if allb else None,
        "latency_ms_cache_miss": {"p50": pctl(miss_lat, 50), "p95": pctl(miss_lat, 95)},
        "latency_ms_cache_hit": {"p50": pctl(hits, 50), "p95": pctl(hits, 95), "n": len(hits)},
        "cache_hits_second_pass": f"{len(hits)}/{len(hit_rows)}",
        "failures": [r for r in rows if r["recall"] < 1 or not r["answer_ok"]],
        "rows": rows,
    }
