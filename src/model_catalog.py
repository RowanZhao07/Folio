"""Offline, allow-listed generation models. Selecting a model never downloads it."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import REPO_ROOT


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    path: str
    parameters: str = ''
    backend: str = 'transformers'


def local_model_ready(location: str) -> bool:
    """Check configuration, tokenizer and every weight shard, without network access."""
    try:
        path = Path(location)
        if not path.is_dir():
            from huggingface_hub import snapshot_download
            path = Path(snapshot_download(location, local_files_only=True))
        if not (path / 'config.json').is_file():
            return False
        tokenizer = any((path / n).is_file() for n in ('tokenizer.json', 'tokenizer.model', 'vocab.txt'))
        weights = any((path / n).is_file() for n in ('model.safetensors', 'pytorch_model.bin'))
        for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
            if (path / name).is_file():
                shards = set(json.loads((path / name).read_text('utf8')).get('weight_map', {}).values())
                weights = bool(shards) and all((path / shard).is_file() for shard in shards)
        return tokenizer and weights
    except (OSError, ValueError, ImportError):
        return False


def model_catalog(cfg):
    default_label = Path(cfg.llm_model_path).name
    default = ModelSpec('default', default_label, cfg.llm_model_path,
                        '1.5B' if '1.5B' in default_label else '', cfg.llm_backend)
    if cfg.llm_backend == 'rule':
        default = ModelSpec('default', '手册原文', '', backend='rule')
        return {'default': default}
    return {
        'default': default,
        'minimind2': ModelSpec('minimind2', 'MiniMind2', str(REPO_ROOT / 'models' / 'MiniMind2'), '104M'),
    }
