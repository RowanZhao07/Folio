"""Stop only the server process launched from this project directory."""
import json
import os
from pathlib import Path
import signal
import subprocess

ROOT = Path(__file__).resolve().parent.parent
pid_file = ROOT / 'runtime' / 'server.pid'
if not pid_file.exists():
    print('No server PID was recorded.')
    raise SystemExit(0)
pid = int(pid_file.read_text(encoding='ascii').strip())
if pid <= 0:
    raise ValueError('Invalid server PID')
query = f"Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}' | Select-Object CommandLine | ConvertTo-Json -Compress"
result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', query],
                        capture_output=True, text=True, check=True,
                        creationflags=subprocess.CREATE_NO_WINDOW)
info = json.loads(result.stdout) if result.stdout.strip() else None
if not info:
    print('Folio is already stopped.')
elif str(ROOT / 'scripts' / 'run_ui.py').casefold() in (info.get('CommandLine') or '').casefold():
    os.kill(pid, signal.SIGTERM)
    print('Folio stopped.')
else:
    print('PID belongs to another process; no process was stopped.')
    raise SystemExit(1)
