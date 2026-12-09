@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Folio: first run, preparing the Python environment...
    powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\bootstrap_venv.ps1"
    if errorlevel 1 (
        echo.
        echo Environment setup failed. Copy the messages above to the maintainer.
        pause
        exit /b 1
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo .venv\Scripts\python.exe is still missing after setup.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -X utf8 "scripts\launch_local.py" %*
set "folio_exit=%errorlevel%"
popd
if not "%folio_exit%"=="0" pause
exit /b %folio_exit%
