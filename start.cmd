@echo off
cd /d "%~dp0"
curl.exe -fsS --max-time 2 http://127.0.0.1:8516/_stcore/health >nul 2>&1
if not errorlevel 1 (
 start "" http://127.0.0.1:8516
 exit /b
)
set "PY=python"
if exist python.local set /p PY=<python.local
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8516 --browser.gatherUsageStats false --server.headless false --browser.serverAddress 127.0.0.1
pause
