#!/usr/bin/env bash
# Stop the UI, the backend and the Qdrant server started by this project.
cd "$(dirname "$0")"

if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe
else PY=.venv/bin/python; fi

stop_port() {  # stop whatever listens on this port
  local port=$1 name=$2 pids
  if command -v netstat >/dev/null && [ "${OS:-}" = "Windows_NT" ]; then
    pids=$(netstat -ano | awk -v p=":$port" '$2 ~ p"$" && $4 == "LISTENING" {print $5}' | sort -u)
    for pid in $pids; do taskkill //F //T //PID "$pid" >/dev/null 2>&1; done
  else
    pids=$(lsof -ti tcp:"$port" -sTCP:LISTEN 2>/dev/null || true)
    [ -n "$pids" ] && kill $pids 2>/dev/null
  fi
  if [ -n "$pids" ]; then echo "Stopped $name (port $port)."; else echo "$name was not running."; fi
}

stop_port 8501 "UI"
stop_port 8000 "backend"
"$PY" -m app.retrieval.qdrant_server stop
