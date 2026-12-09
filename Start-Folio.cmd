@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing: .venv\Scripts\python.exe
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "scripts\launch_local.py" %*
set "folio_exit=%errorlevel%"
popd
if not "%folio_exit%"=="0" pause
exit /b %folio_exit%
