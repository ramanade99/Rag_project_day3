"""Run the KPI evaluation on a fresh runtime:  python scripts/run_eval.py [--embedding hash|bge] [--out docs/eval_report.json]"""
import argparse
import json
import tempfile
from pathlib import Path

from hcgrag.config import ROOT, Settings
from hcgrag.evaluation import evaluate
from hcgrag.runtime import Runtime

ap = argparse.ArgumentParser()
ap.add_argument("--embedding", default="hash")
ap.add_argument("--set", default="eval_set.json")
ap.add_argument("--out", default=str(ROOT / "docs" / "eval_report.json"))
a = ap.parse_args()
s = Settings(data_dir=Path(tempfile.mkdtemp()), embedding_backend=a.embedding)
rt = Runtime(s, start_hub=True)
rep = evaluate(rt, ROOT / "data" / "eval" / a.set)
rt.close()
Path(a.out).write_text(json.dumps(rep, indent=1))
print(json.dumps({k: v for k, v in rep.items() if k not in ("rows", "failures")}, indent=1))
for f in rep["failures"]:
    print("FAIL", f["id"], "recall", f["recall"], "ok", f["answer_ok"], "missing", f["missing"])
