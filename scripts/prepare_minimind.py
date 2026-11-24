"""Explicit, reproducible MiniMind2 setup; never imported by the offline server.

Run: .venv/Scripts/python.exe scripts/prepare_minimind.py
Verify without network: add --verify-only.

Only the pinned, allowlisted model data and upstream notices are downloaded.
No remote Python files are downloaded or executed. Inference must use
local_files_only=True, trust_remote_code=False and safetensors weights.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "jingyaogong/MiniMind2"
REVISION = "d18103e50a735dfb8ab801183be734bc635dfc22"
LICENSE_REVISION = "2de2308d71750b44d56fd28cd8756239eee18957"
LICENSE_URL = f"https://raw.githubusercontent.com/jingyaogong/minimind/{LICENSE_REVISION}/LICENSE"

# Sizes and Git blob identities are from the pinned Hugging Face repository.
# The weights use their upstream LFS SHA256, not the small Git LFS pointer hash.
FILES = {
    "config.json": (667, "git-sha1", "5a66962fbffde1f812633cd23c3c6ce2f218ecb4"),
    "generation_config.json": (111, "git-sha1", "cad70450c60ac762d62907c99945fa671e9a9dd8"),
    "tokenizer.json": (439547, "git-sha1", "b255122b500f7bafb3efaa10c22359abc6a84e8a"),
    "tokenizer_config.json": (1029, "git-sha1", "141b5556284867995311e843def77790ed82db83"),
    "special_tokens_map.json": (583, "git-sha1", "7b002c2c729bf5178fa9b01b57d5f09a83976c6a"),
    "chat_template.jinja": (3342, "git-sha1", "9221c1f375ed33d5f52d12d8d7bd774247ab44be"),
    "model.safetensors": (208078080, "sha256", "71d2a54d625bb1a91bcde6a146f1bc32afe62ea1f7d067a8ffe4ee7dc810dee4"),
    "README.md": (91097, "git-sha1", "825e46d1892a83abf393ae7347b3409fb8f2da15"),
    "README_en.md": (100593, "git-sha1", "48b4e6a3bbe8243482c0b822b877be6bcb8644a0"),
    "LICENSE": (11357, "sha256", "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
}


def source_url(name: str) -> str:
    if name not in FILES:
        raise ValueError("File is not in the pinned download allowlist")
    if name == "LICENSE":
        return LICENSE_URL
    return f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}?download=true"


def verify(path: Path, expected: tuple[int, str, str]) -> dict:
    size, algorithm, digest = expected
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path.name}: missing file or unexpected size (expected {size})")
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha256.update(block)
            git_sha1.update(block)
    actual = sha256.hexdigest() if algorithm == "sha256" else git_sha1.hexdigest()
    if actual != digest:
        raise ValueError(f"{path.name}: pinned {algorithm} verification failed")
    return {"bytes": size, "sha256": sha256.hexdigest(),
            "upstream_digest_algorithm": algorithm, "upstream_digest": digest}


def download(name: str, destination: Path) -> dict:
    path = destination / name
    try:
        result = verify(path, FILES[name])
        print(f"Verified existing {name}", flush=True)
        return result
    except ValueError:
        pass
    partial = path.with_name(path.name + ".part")
    expected_size = FILES[name][0]
    for attempt in range(3):
        try:
            # Partial downloads can resume, but only a fully verified file is installed.
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= expected_size:
                offset = 0
            headers = {"User-Agent": "Folio-model-setup/0.7"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(source_url(name), headers=headers)
            with urllib.request.urlopen(request, timeout=45) as response:
                if response.status != 206:
                    offset = 0
                elif not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"{name}: inconsistent range response")
                received = offset
                next_report = received + 16 * 1024 * 1024
                with partial.open("ab" if offset else "wb") as stream:
                    while block := response.read(1024 * 1024):
                        received += len(block)
                        if received > expected_size:
                            raise ValueError(f"{name}: response exceeds pinned file size")
                        stream.write(block)
                        if received >= next_report:
                            print(f"{name}: {received / 1048576:.1f} / {expected_size / 1048576:.1f} MiB", flush=True)
                            next_report = received + 16 * 1024 * 1024
            result = verify(partial, FILES[name])
            partial.replace(path)
            print(f"Downloaded and verified {name}", flush=True)
            return result
        except (OSError, ValueError, urllib.error.URLError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not prepare {name}: {exc}") from exc
            print(f"Retrying {name}: {type(exc).__name__}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def validate_model_metadata(destination: Path) -> None:
    config = json.loads((destination / "config.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((destination / "tokenizer_config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "llama" or config.get("architectures") != ["LlamaForCausalLM"]:
        raise ValueError("Pinned model must use the built-in Transformers Llama implementation")
    if config.get("auto_map") or tokenizer.get("auto_map"):
        raise ValueError("Remote-code model/tokenizer mappings are not supported")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "MiniMind2")
    parser.add_argument("--verify-only", action="store_true", help="Verify the local pinned files without network access")
    args = parser.parse_args()
    destination = args.output.resolve()
    if not args.verify_only:
        destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, expected in FILES.items():
        records[name] = verify(destination / name, expected) if args.verify_only else download(name, destination)
        records[name]["url"] = source_url(name)
    validate_model_metadata(destination)
    if not args.verify_only:
        manifest = {
            "repository": REPOSITORY, "revision": REVISION,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "format": "safetensors", "trust_remote_code": False,
            "license": {
                "id": "Apache-2.0", "source": LICENSE_URL,
                "source_revision": LICENSE_REVISION,
                "note": "The pinned model README declares Apache-2.0 but its LICENSE link is missing in the model snapshot. The included license text comes from the author's MiniMind source repository at the recorded revision.",
            },
            "files": records,
        }
        manifest_path = destination / "download-manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"MiniMind2 files verified: {destination}")
    print("No inference was performed. Use local_files_only=True and trust_remote_code=False.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
