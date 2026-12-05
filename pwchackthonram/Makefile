.PHONY: setup test eval redteam run stop load report
PY ?= .venv/bin/python
setup: ; python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
test: ; HCG_EMBEDDING_BACKEND=hash $(PY) -m pytest -q
eval: ; $(PY) scripts/run_eval.py
redteam: ; $(PY) tests/red_team/run_redteam.py
run: ; scripts/run_local.sh start
stop: ; scripts/run_local.sh stop
load: ; $(PY) tests/load/py_load_test.py --peak 1000 --stage-secs 10
report: ; $(PY) scripts/make_submission_report.py
