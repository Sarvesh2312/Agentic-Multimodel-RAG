@echo off
rem Stop the UI, the backend and the Qdrant server started by this project.
setlocal
cd /d "%~dp0"
call :stop_port 8501 UI
call :stop_port 8000 backend
".venv\Scripts\python.exe" -m app.retrieval.qdrant_server stop
exit /b 0

:stop_port
set FOUND=
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /r /c:":%1 .*LISTENING"') do (
  taskkill /F /T /PID %%p >nul 2>&1
  set FOUND=1
)
if defined FOUND (echo Stopped %2 on port %1.) else (echo %2 was not running.)
exit /b 0
