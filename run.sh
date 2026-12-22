#!/usr/bin/env bash
# Start the backend (API + ingestion worker) and the UI in the background.
#   ./run.sh        then open http://localhost:8501
#   ./kill.sh       stops everything
# Logs: data/logs/api.log and data/logs/ui.log
set -euo pipefail
cd "$(dirname "$0")"

API_PORT=8000
UI_PORT=8501
LOGS=data/logs
mkdir -p "$LOGS"

if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe   # Windows (Git Bash)
elif [ -x .venv/bin/python ]; then PY=.venv/bin/python                # Linux / macOS
else echo "No .venv found. Run: uv sync"; exit 1; fi

up() { "$PY" -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=2)" "$1" 2>/dev/null; }

if up "http://127.0.0.1:$API_PORT/health" || up "http://127.0.0.1:$UI_PORT"; then
  echo "Already running (ports $API_PORT/$UI_PORT in use). Run ./kill.sh first."; exit 1
fi
[ -f .env ] || { echo "No .env file. Copy .env.example to .env and add an API key."; exit 1; }

# Qdrant (search database), then first-time setup if there are no documents yet.
"$PY" -m app.retrieval.qdrant_server start
if ! "$PY" -c "import sqlite3,sys; sys.exit(0 if sqlite3.connect('data/app.sqlite').execute('select count(*) from documents').fetchone()[0] else 1)" 2>/dev/null; then
  echo "First run: downloading and indexing the corpus (10-15 minutes)..."
  "$PY" run.py setup
fi

echo "Starting backend on port $API_PORT..."
nohup "$PY" -m uvicorn app.api.main:app --host 127.0.0.1 --port "$API_PORT" > "$LOGS/api.log" 2>&1 &
for _ in $(seq 1 150); do
  up "http://127.0.0.1:$API_PORT/health" && break
  sleep 2
done
up "http://127.0.0.1:$API_PORT/health" || { echo "Backend did not start; see $LOGS/api.log"; exit 1; }

echo "Starting UI on port $UI_PORT..."
API_URL="http://127.0.0.1:$API_PORT" nohup "$PY" -m streamlit run ui/app.py \
  --server.headless=true --server.address=127.0.0.1 --server.port="$UI_PORT" \
  --browser.gatherUsageStats=false > "$LOGS/ui.log" 2>&1 &
for _ in $(seq 1 30); do
  up "http://127.0.0.1:$UI_PORT" && break
  sleep 1
done

echo
echo "Ready."
echo "  UI:       http://localhost:$UI_PORT"
echo "  API docs: http://localhost:$API_PORT/docs"
echo "  Users:    admin, fiona (finance), sam (security); passwords in data/demo-passwords.txt"
echo "  Logs:     $LOGS/api.log, $LOGS/ui.log"
echo "  Stop:     ./kill.sh"
