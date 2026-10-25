"""Start the configured local Folio server and open its workspace."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
URL = 'http://127.0.0.1:7860'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health():
    try:
        with opener.open(URL + '/api/health', timeout=2) as response:
            data = json.load(response)
        return data if data.get('product') == 'Folio' else None
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(HF_HOME=str(ROOT / 'models' / 'huggingface'), HF_HUB_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', ANONYMIZED_TELEMETRY='False',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', TOKENIZERS_PARALLELISM='false')
    local_model = ROOT / 'models' / 'Qwen2.5-1.5B-Instruct'
    if (local_model / 'model.safetensors').exists():
        env['FOLIO_MODEL_PATH'] = local_model.relative_to(ROOT).as_posix()
    existing = health()
    process = None
    if not existing:
        (ROOT / 'runtime').mkdir(exist_ok=True)
        with (ROOT / 'runtime' / 'server.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts' / 'run_ui.py')],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        (ROOT / 'runtime' / 'server.pid').write_text(str(process.pid), encoding='ascii')
    print('Folio: ' + URL, flush=True)
    print('Waiting for the local model. Logs: runtime/server.log', flush=True)
    for _ in range(180):
        status = health()
        if status and status.get('status') == 'ready':
            print(json.dumps(status, ensure_ascii=True), flush=True)
            if not args.no_browser:
                # A fresh navigation also replaces HTML cached by earlier builds.
                webbrowser.open(URL + '/?launch=' + str(time.time_ns()))
            return 0
        if status and status.get('status') == 'error':
            print('Startup failed. Please read runtime/server.log.', flush=True)
            return 1
        if process is not None and process.poll() is not None:
            print('Server exited. Please read runtime/server.log.', flush=True)
            return 1
        time.sleep(1)
    print('Startup is still in progress. Please read runtime/server.log.', flush=True)
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
