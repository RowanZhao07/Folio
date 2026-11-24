"""Resolve the same offline model locations for launch and installation checks."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def model_environment(base=None, root=ROOT):
    env = dict(os.environ if base is None else base)
    project_hf = root / 'models' / 'huggingface'
    bge = project_hf / 'hub' / 'models--BAAI--bge-small-zh-v1.5' / 'snapshots'
    # Preserve explicitly selected caches and the normal Hugging Face cache.
    # A teammate's absent local directory must not hide already cached weights.
    if bge.is_dir() and any(bge.glob('*/config.json')):
        env.setdefault('HF_HOME', str(project_hf))
    local = root / 'models' / 'Qwen2.5-1.5B-Instruct'
    if (local / 'config.json').is_file():
        env.setdefault('FOLIO_MODEL_PATH', str(local))
    env.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', ANONYMIZED_TELEMETRY='False',
               PYTHONUTF8='1', PYTHONIOENCODING='utf-8', TOKENIZERS_PARALLELISM='false')
    return env


def cached_model_files(model):
    path = Path(model)
    if not path.is_dir():
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(model, local_files_only=True))
    if not (path / 'config.json').is_file():
        return False, str(path) + ': missing config.json'
    weights = any((path / n).is_file() for n in ('model.safetensors', 'pytorch_model.bin'))
    for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        if (path / name).is_file():
            files = set(json.loads((path / name).read_text('utf8')).get('weight_map', {}).values())
            weights = bool(files) and all((path / n).is_file() for n in files)
    tokenizer = any((path / n).is_file() for n in ('tokenizer.json', 'tokenizer.model', 'vocab.txt'))
    return weights and tokenizer, str(path)
