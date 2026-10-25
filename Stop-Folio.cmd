@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" "scripts\stop_local.py"
if errorlevel 1 pause
