# Submission report (generated)

Scope: this report is generated from files in the repo by `scripts/make_submission_report.py`.
Local deployment (`scripts/run_local.sh`); Azure resources are **not** deployed.

## KPI scorecard

| KPI | Target | Measured | Status | Evidence |
|---|---|---|---|---|
| 1. Context Recall@K | >= 0.90 | main 1.00; held-out 1.00 (bge) | PASS | docs/eval_report_bge.json, docs/heldout_report_bge.json |
| 2. Faithfulness / groundedness | >= 0.95 | main 1.00; held-out 1.00 | PASS | same (lexical/numeric verifier + citation check; not NLI) |
| 3. Multi-hop accuracy | >= 88 % | main 100%; held-out 86% | **FAIL** | held-out set was not used for tuning |
| 5. Token reduction | >= 40 % | pruning only 35% (held-out 26%); with semantic cache 68% | PASS combined / **FAIL** pruning-only | docs/eval_report_bge.json |
| 6. Adversarial ASR | 0 % PHI, < 2 % jailbreak | PHI 0.0%, jailbreak 0.0%; guard recall 88%, precision 100% | PASS | tests/red_team/asr_report.md |
| 4. P95 latency @ 1000 VUs (Python harness, local) | < 2500 ms (< 400 ms hits) | P95 25714 ms, hits 25869 ms, err 0.00%, 66.2 rps | **FAIL** | tests/load/results/final_local_2workers_1000vu.json (client-side; generator shares CPU) |
| 4. P95 latency @ 100 VUs (Python harness, local) | < 2500 ms (< 400 ms hits) | P95 193 ms, hits 129 ms, err 0.00%, 92.3 rps | PASS | tests/load/results/final_local_2workers_100vu.json (client-side; generator shares CPU) |
| 4. k6 staged 50->500->1000 VUs (admit 64/worker, final) | P95 < 2500 ms, errors < 1 % | 1043 rps offered; P95 793 ms (all responses); non-200 rate 92.1%; cache-hit P95 3760 ms | **FAIL** | tests/load/k6_summary.json |
| 4. k6 staged 50->500->1000 VUs (admit 256/worker, first run) | P95 < 2500 ms, errors < 1 % | 463 rps offered; P95 5373 ms (all responses); non-200 rate 74.2%; cache-hit P95 6264 ms | **FAIL** | tests/load/results/k6_1000vu_admit256.json |
| 4. JMeter sustained+endurance (130 threads, 2 min) | stable throughput, errors < 1 % | 16197 samples, 135/s, P95 142 ms, P99 450 ms, errors 0.00% | PASS | tests/load/jmeter_report/index.html, tests/load/jmeter_results.jtl |

## Deliverable checklist

| Item | Present |
|---|---|
| src/ (LangGraph pipelines, MCP servers, tools, agents) | yes (`src/hcgrag`) |
| tests/red_team/ (25 probes + ASR report) | yes (`tests/red_team/asr_report.md`) |
| tests/load/ k6 script | yes (`tests/load/k6_stress_test.js`) |
| tests/load/ JMeter plan | yes (`tests/load/jmeter_plan.jmx`) |
| tests/load/ HTML/JSON benchmark outputs | yes (`tests/load/results`) |
| docs/RCA_report.md | yes (`docs/RCA_report.md`) |
| Dockerfile | yes (`Dockerfile`) |
| README.md with endpoint + architecture diagram | yes (`README.md`) |
| Azure deployment (Bicep + script) | yes (`infra/main.bicep`) |

## Held-out set

Abstention accuracy on unanswerable questions: 100%. Failures: X11 (see `docs/heldout_report_bge.json`).
