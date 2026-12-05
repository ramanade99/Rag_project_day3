#!/usr/bin/env bash
# Local deployment without Docker.   scripts/run_local.sh start|stop|status|logs
#   HCG_EMBEDDING_BACKEND=bge|hash|auto (default auto)   WORKERS=2   PORT=8000   HCG_API_KEYS/HCG_ADMIN_KEY optional
# Workers use per-process in-memory caches unless HCG_REDIS_URL is set (docker-compose provides Redis).
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-8000}; WORKERS=${WORKERS:-1}; RUN=var/run; mkdir -p "$RUN"
PY=${PYTHON:-.venv/bin/python}
case "${1:-start}" in
  start)
    if [ ! -x "$PY" ]; then python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"; fi
    [ -f "$RUN/pid" ] && kill -0 "$(cat $RUN/pid)" 2>/dev/null && { echo "already running (pid $(cat $RUN/pid))"; exit 0; }
    echo "[1/3] ingest tenants (steps 1-6)"; $PY -m hcgrag.cli ingest
    echo "[2/3] start API ($WORKERS workers) on :$PORT"
    PORT=$PORT WEB_CONCURRENCY=$WORKERS nohup $PY -m hcgrag.api > "$RUN/server.log" 2>&1 &
    echo $! > "$RUN/pid"
    echo "[3/3] wait for readiness"
    for i in $(seq 1 120); do curl -sf "localhost:$PORT/readyz" >/dev/null && break; sleep 1; done
    curl -s "localhost:$PORT/readyz"; echo
    echo "UI: http://localhost:$PORT/ui/   API docs: http://localhost:$PORT/docs   logs: $RUN/server.log";;
  stop)
    [ -f "$RUN/pid" ] && kill "$(cat $RUN/pid)" 2>/dev/null && rm -f "$RUN/pid" && echo stopped || echo "not running";;
  status) curl -s "localhost:$PORT/readyz" || echo "down";;
  logs) tail -n 50 -f "$RUN/server.log";;
esac
