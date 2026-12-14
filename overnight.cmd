@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
set "PY=python"
if exist python.local set /p PY=<python.local
"%PY%" -u night.py %*
if errorlevel 1 (echo Stopped. Check messages above.) else (echo Complete. Check runs.)
pause
