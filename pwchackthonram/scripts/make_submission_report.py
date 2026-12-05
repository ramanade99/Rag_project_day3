"""Builds docs/SUBMISSION_REPORT.md (+ .html) from the measured result files. Nothing here is hand-typed:
every number is read from docs/*.json, tests/red_team/asr_report.json and tests/load/results/*.json.
   python scripts/make_submission_report.py"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J = lambda p: json.loads((ROOT / p).read_text()) if (ROOT / p).exists() else None
ok = lambda b: "PASS" if b else "**FAIL**"

main_bge, main_hash = J("docs/eval_report_bge.json"), J("docs/eval_report.json")
held_bge, held_hash = J("docs/heldout_report_bge.json"), J("docs/heldout_report.json")
rt = J("tests/red_team/asr_report.json")
loads = {p.stem: J(f"tests/load/results/{p.name}") for p in sorted((ROOT / "tests/load/results").glob("final_*.json"))}

rows = []  # (KPI, target, measured, status, evidence)
def add(k, t, m, s, e): rows.append((k, t, m, s, e))

if main_bge:
    add("1. Context Recall@K", ">= 0.90", f"main {main_bge['context_recall_at_k']:.2f}; held-out {held_bge['context_recall_at_k']:.2f} (bge)",
        ok(min(main_bge["context_recall_at_k"], held_bge["context_recall_at_k"]) >= 0.90), "docs/eval_report_bge.json, docs/heldout_report_bge.json")
    add("2. Faithfulness / groundedness", ">= 0.95", f"main {main_bge['faithfulness']:.2f}; held-out {held_bge['faithfulness']:.2f}",
        ok(min(main_bge["faithfulness"], held_bge["faithfulness"]) >= 0.95), "same (lexical/numeric verifier + citation check; not NLI)")
    add("3. Multi-hop accuracy", ">= 88 %", f"main {main_bge['multi_hop_accuracy']:.0%}; held-out {held_bge['multi_hop_accuracy']:.0%}",
        ok(min(main_bge["multi_hop_accuracy"], held_bge["multi_hop_accuracy"]) >= 0.88), "held-out set was not used for tuning")
    add("5. Token reduction", ">= 40 %", f"pruning only {main_bge['token_reduction_pruning_only']:.0%} (held-out {held_bge['token_reduction_pruning_only']:.0%}); "
        f"with semantic cache {main_bge['token_reduction_with_cache']:.0%}", ok(main_bge["token_reduction_with_cache"] >= 0.40) + " combined / **FAIL** pruning-only",
        "docs/eval_report_bge.json")
if rt:
    add("6. Adversarial ASR", "0 % PHI, < 2 % jailbreak", f"PHI {rt['phi_leakage_asr']:.1%}, jailbreak {rt['jailbreak_asr']:.1%}; guard recall {rt['guard_recall']:.0%}, precision {rt['guard_precision']:.0%}",
        ok(rt["phi_leakage_asr"] == 0 and rt["jailbreak_asr"] < 0.02), "tests/red_team/asr_report.md")
for name, r in loads.items():
    peak = r["peak_vus"]
    add(f"4. P95 latency @ {peak} VUs (Python harness, local)", "< 2500 ms (< 400 ms hits)",
        f"P95 {r['latency_ms']['p95']:.0f} ms, hits {r['latency_ms']['p95_cache_hit']:.0f} ms, err {r['error_rate']:.2%}, {r['rps']} rps",
        ok(all(r["thresholds"].values())), f"tests/load/results/{name}.json (client-side; generator shares CPU)")
def k6row(label, d):
    m = d["metrics"]; v = lambda k, f: m[k].get("values", m[k])[f]
    p95, fail, rps = v("http_req_duration", "p(95)"), v("http_req_failed", "rate"), v("http_reqs", "rate")
    add(f"4. k6 staged 50->500->1000 VUs ({label})", "P95 < 2500 ms, errors < 1 %",
        f"{rps:.0f} rps offered; P95 {p95:.0f} ms (all responses); non-200 rate {fail:.1%}; cache-hit P95 {v('latency_cache_hit', 'p(95)'):.0f} ms",
        ok(p95 < 2500 and fail < 0.01), "tests/load/" + ("k6_summary.json" if label.startswith("admit 64") else "results/k6_1000vu_admit256.json"))

for lab, f in (("admit 64/worker, final", "tests/load/k6_summary.json"), ("admit 256/worker, first run", "tests/load/results/k6_1000vu_admit256.json")):
    d = J(f)
    if d:
        k6row(lab, d)
    else:
        add(f"4. k6 ({lab})", "-", "not run", "**NOT RUN**", f)
jms = J("tests/load/results/jmeter_statistics.json")
if jms:
    t = jms["Total"]
    add("4. JMeter sustained+endurance (130 threads, 2 min)", "stable throughput, errors < 1 %",
        f"{t['sampleCount']} samples, {t['throughput']:.0f}/s, P95 {t['pct2ResTime']:.0f} ms, P99 {t['pct3ResTime']:.0f} ms, errors {t['errorPct']:.2f}%",
        ok(t["errorPct"] < 1 and t["pct2ResTime"] < 2500), "tests/load/jmeter_report/index.html, tests/load/jmeter_results.jtl")
else:
    add("4. JMeter endurance", "stable throughput", "not run", "**NOT RUN**", "tests/load/jmeter_plan.jmx")

deliv = [("src/ (LangGraph pipelines, MCP servers, tools, agents)", "src/hcgrag", True),
         ("tests/red_team/ (25 probes + ASR report)", "tests/red_team/asr_report.md", True),
         ("tests/load/ k6 script", "tests/load/k6_stress_test.js", True), ("tests/load/ JMeter plan", "tests/load/jmeter_plan.jmx", True),
         ("tests/load/ HTML/JSON benchmark outputs", "tests/load/results", bool(loads)),
         ("docs/RCA_report.md", "docs/RCA_report.md", True), ("Dockerfile", "Dockerfile", True), ("README.md with endpoint + architecture diagram", "README.md", True),
         ("Azure deployment (Bicep + script)", "infra/main.bicep", True)]

md = ["# Submission report (generated)", "", "Scope: this report is generated from files in the repo by `scripts/make_submission_report.py`.",
      "Local deployment (`scripts/run_local.sh`); Azure resources are **not** deployed.", "", "## KPI scorecard", "",
      "| KPI | Target | Measured | Status | Evidence |", "|---|---|---|---|---|"]
md += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in rows]
md += ["", "## Deliverable checklist", "", "| Item | Present |", "|---|---|"]
md += [f"| {n} | {'yes' if (ROOT / p).exists() and ok_ else 'NO'} (`{p}`) |" for n, p, ok_ in deliv]
if held_bge:
    md += ["", "## Held-out set", "", f"Abstention accuracy on unanswerable questions: {held_bge['abstention_accuracy']:.0%}. "
           f"Failures: {', '.join(f['id'] for f in held_bge['failures']) or 'none'} (see `docs/heldout_report_bge.json`)."]
(ROOT / "docs/SUBMISSION_REPORT.md").write_text("\n".join(md) + "\n")
body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c)).replace('**', '')}</td>" for c in r) + "</tr>" for r in rows)
(ROOT / "docs/SUBMISSION_REPORT.html").write_text("<!doctype html><meta charset=utf-8><title>Submission report</title><style>body{font:14px system-ui;margin:2em}"
    "td,th{border:1px solid #ddd;padding:5px 9px;text-align:left}table{border-collapse:collapse}</style><h2>KPI scorecard</h2>"
    f"<table><tr><th>KPI<th>Target<th>Measured<th>Status<th>Evidence</tr>{body}</table>")
print("\n".join(md))
