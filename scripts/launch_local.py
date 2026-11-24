"""Start the configured local Folio server and open its workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from local_models import model_environment

ROOT = Path(__file__).resolve().parent.parent
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health(url):
    try:
        with opener.open(url + '/api/health', timeout=2) as response:
            data = json.load(response)
        return data if data.get('product') == 'Folio' else None
    except (OSError, ValueError, AttributeError):
        return None


def local_endpoint():
    preferred = int(os.environ.get('FOLIO_PORT', 7860))
    if not 1 <= preferred <= 65535:
        raise ValueError('FOLIO_PORT 必须为 1 至 65535')
    ports = list(range(preferred, min(65536, preferred + 16)))
    record = ROOT / 'runtime' / 'server.port'
    if record.exists():
        try:
            last = int(record.read_text(encoding='ascii'))
            if last in ports and health(f'http://127.0.0.1:{last}'):
                return last
        except (ValueError, OSError):
            pass
    for port in ports:
        if health(f'http://127.0.0.1:{port}'):
            return port
        # On Windows a wildcard listener may coexist with a loopback bind.
        # Binding alone can therefore hide another application's local endpoint.
        with socket.socket() as listener:
            listener.settimeout(.3)
            if listener.connect_ex(('127.0.0.1', port)) == 0:
                continue
        with socket.socket() as probe:
            if os.name == 'nt':
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    raise RuntimeError('本机端口已占用，请通过 FOLIO_PORT 指定端口')


def code_revision():
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode() + p.read_bytes()
                                  for p in sorted((ROOT / 'src').glob('*.py')))).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    env = model_environment()
    port = local_endpoint()
    env['FOLIO_PORT'] = str(port)
    url = f'http://127.0.0.1:{port}'
    existing = health(url)
    if existing and existing.get('code_sha256') != code_revision():
        if existing.get('active_requests'):
            print('Folio has a running answer. Finish or stop it, then launch again to load the updated code.', flush=True)
            return 1
        print('Folio code changed; restarting the local server.', flush=True)
        stopped = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'stop_local.py')], cwd=ROOT)
        if stopped.returncode:
            return stopped.returncode
        for _ in range(50):
            if health(url) is None:
                break
            time.sleep(.1)
        if health(url) is not None:
            print('The recorded Folio server could not be stopped. Please close it before relaunching.', flush=True)
            return 1
        existing = None
        port = local_endpoint()
        env['FOLIO_PORT'] = str(port)
        url = f'http://127.0.0.1:{port}'
    process = None
    if not existing:
        (ROOT / 'runtime').mkdir(exist_ok=True)
        with (ROOT / 'runtime' / 'server.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'scripts' / 'run_ui.py')],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        (ROOT / 'runtime' / 'server.pid').write_text(str(process.pid), encoding='ascii')
    print('Folio: ' + url, flush=True)
    print('Waiting for the local model. Logs: runtime/server.log', flush=True)
    for _ in range(180):
        status = health(url)
        if status and status.get('status') == 'ready':
            (ROOT / 'runtime' / 'server.port').write_text(str(port), encoding='ascii')
            print(json.dumps(status, ensure_ascii=True), flush=True)
            if status.get('model_state') == 'unavailable':
                print('Local model is unavailable; only evidence mode is usable. Read runtime/server.log.', flush=True)
                return 1
            if not args.no_browser:
                # A fresh navigation also replaces HTML cached by earlier builds.
                webbrowser.open(url + '/?launch=' + str(time.time_ns()))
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
