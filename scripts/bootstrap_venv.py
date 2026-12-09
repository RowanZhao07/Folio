"""Create or repair the project .venv so Start-Folio.cmd always has a working Python.

Order:
1. If .venv works, do nothing.
2. Else, if a sibling venv works (../Agent4Data/.venv or $FOLIO_VENV or ../folio-gh/.venv),
   link it as a Windows junction — instant, no downloads.
3. Else create a fresh .venv and pip install requirements.txt (needs network).

Run with any Python 3.10+:  python scripts/bootstrap_venv.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PY = VENV / "Scripts" / "python.exe"
CHECK = "import fastapi, uvicorn, pymupdf, jieba, langgraph"


def works(python: Path | str | None) -> bool:
    if not python:
        return False
    python = Path(python)
    if not python.exists():
        return False
    try:
        subprocess.run([str(python), "-c", CHECK], check=True, capture_output=True, timeout=180)
        return True
    except Exception:
        return False


def retire(path: Path) -> bool:
    if not path.exists():
        return True
    if not (path / "pyvenv.cfg").exists():
        print(f"{path} exists but is not a venv; not touching it.")
        return False
    stamp = time.strftime("%Y%m%d%H%M%S")
    path.rename(path.with_name(f".venv.broken-{stamp}"))
    print(f"moved broken venv to .venv.broken-{stamp}")
    return True


def link(target: Path) -> bool:
    if not retire(VENV):
        return False
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(VENV), str(target)],
        capture_output=True, text=True,
    )
    print((result.stdout or result.stderr or "").strip())
    return result.returncode == 0


def link_assets() -> None:
    """模型目录不在这个副本里时，用 junction 指到相邻的已下载副本，避免再下一遍。"""
    for name in ("Qwen3", "models"):
        target = ROOT / name
        if target.exists():
            continue
        for candidate in (ROOT.parent / "Agent4Data" / name, ROOT.parent / "folio-gh" / name):
            if candidate.exists():
                result = subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(target), str(candidate)],
                    capture_output=True, text=True,
                )
                print((result.stdout or result.stderr or "").strip())


def main() -> int:
    if works(PY):
        print(f"venv ready: {VENV}")
        link_assets()
        return 0

    candidates = [
        os.environ.get("FOLIO_VENV"),
        ROOT.parent / "Agent4Data" / ".venv",
        ROOT.parent / "folio-gh" / ".venv",
    ]
    for candidate in candidates:
        candidate = Path(candidate) if candidate else None
        if candidate and works(candidate / "Scripts" / "python.exe"):
            print(f"linking {VENV} -> {candidate}")
            if link(candidate):
                if works(PY):
                    link_assets()
                    return 0
                return 1

    print("creating a fresh .venv (needs network; may take a while)")
    if not retire(VENV):
        return 1
    subprocess.run([sys.executable, "-m", "venv", str(VENV)], check=True)
    subprocess.run([str(PY), "-m", "pip", "install", "--upgrade", "pip"], check=False)
    requirements = ROOT / "requirements.txt"
    if requirements.exists():
        subprocess.run([str(PY), "-m", "pip", "install", "-r", str(requirements)], check=True)
    if works(PY):
        print(f"venv ready: {VENV}")
        link_assets()
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
