@echo off
rem Start the backend (API + ingestion worker) and the UI in the background.
rem   run.bat     then open http://localhost:8501
rem   kill.bat    stops everything
rem Logs: data\logs\api.log, data\logs\ui.log (errors in *.err.log)
setlocal
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
set API_PORT=8000
set UI_PORT=8501

if not exist "%PY%" (echo No .venv found. Run: uv sync & goto :fail)
if not exist .env (echo No .env file. Copy .env.example to .env and add an API key. & goto :fail)

"%PY%" -c "import urllib.request as u; u.urlopen('http://127.0.0.1:%API_PORT%/health', timeout=2)" 2>nul
if not errorlevel 1 (echo Already running. Run kill.bat first. & goto :fail)

rem Qdrant (search database), then first-time setup if there are no documents yet.
"%PY%" -m app.retrieval.qdrant_server start || goto :fail
"%PY%" -c "import sqlite3,sys; sys.exit(0 if sqlite3.connect('data/app.sqlite').execute('select count(*) from documents').fetchone()[0] else 1)" 2>nul
if errorlevel 1 (
  echo First run: downloading and indexing the corpus, 10-15 minutes...
  "%PY%" run.py setup || goto :fail
)

if not exist data\logs mkdir data\logs
set API_URL=http://127.0.0.1:%API_PORT%

echo Starting backend on port %API_PORT% (loads the search models, about a minute)...
powershell -NoProfile -Command "Start-Process -FilePath '%PY%' -ArgumentList '-m','uvicorn','app.api.main:app','--host','127.0.0.1','--port','%API_PORT%' -WindowStyle Hidden -RedirectStandardOutput 'data\logs\api.log' -RedirectStandardError 'data\logs\api.err.log'"
"%PY%" -c "import time,urllib.request as u;exec('for _ in range(150):\n try:\n  u.urlopen(\'http://127.0.0.1:%API_PORT%/health\',timeout=2);break\n except OSError: time.sleep(2)\nelse: raise SystemExit(1)')"
if errorlevel 1 (echo Backend did not start; see data\logs\api.err.log & goto :fail)

echo Starting UI on port %UI_PORT%...
powershell -NoProfile -Command "Start-Process -FilePath '%PY%' -ArgumentList '-m','streamlit','run','ui/app.py','--server.headless=true','--server.address=127.0.0.1','--server.port=%UI_PORT%','--browser.gatherUsageStats=false' -WindowStyle Hidden -RedirectStandardOutput 'data\logs\ui.log' -RedirectStandardError 'data\logs\ui.err.log'"
"%PY%" -c "import time,urllib.request as u;exec('for _ in range(30):\n try:\n  u.urlopen(\'http://127.0.0.1:%UI_PORT%\',timeout=2);break\n except OSError: time.sleep(1)')"

echo.
echo Ready.
echo   UI:       http://localhost:%UI_PORT%
echo   API docs: http://localhost:%API_PORT%/docs
echo   Users:    admin, fiona (finance), sam (security); passwords in data\demo-passwords.txt
echo   Logs:     data\logs\
echo   Stop:     kill.bat
exit /b 0

:fail
exit /b 1
