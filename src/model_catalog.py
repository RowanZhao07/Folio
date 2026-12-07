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
        # GGUF 单文件模型：存在即视为就绪（由 llama-cpp-python 加载）
        if path.suffix.lower() == '.gguf':
            return path.is_file()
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


def _canonical_models():
    """One entry per model family, named after the model itself (no fine-tune aliases)."""
    return {
        'qwen3-4b': ModelSpec('qwen3-4b', 'Qwen3-4B-Instruct-2507 (Q4_K_M)',
                              str(REPO_ROOT / 'Qwen3' / 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'), '4B'),
        'qwen2.5-1.5b': ModelSpec('qwen2.5-1.5b', 'Qwen2.5-1.5B-Instruct',
                                  'Qwen/Qwen2.5-1.5B-Instruct', '1.5B'),
        'minimind2': ModelSpec('minimind2', 'MiniMind2 (104M)',
                               str(REPO_ROOT / 'models' / 'MiniMind2'), '104M'),
    }


def model_catalog(cfg):
    if cfg.llm_backend == 'rule':
        return {'default': ModelSpec('default', 'Manual excerpt', '', backend='rule')}
    canonical = _canonical_models()
    configured = Path(cfg.llm_model_path)
    label = configured.stem
    try:
        resolved = configured.resolve()
    except OSError:
        resolved = configured
    for key in list(canonical):
        spec = canonical[key]
        try:
            same = bool(spec.path) and Path(spec.path).resolve() == resolved
        except OSError:
            same = False
        if same:
            # 配置的就是这一款：用规范英文名，并避免同一模型在菜单里出现两次。
            label = spec.label
            canonical.pop(key)
    catalog = {'default': ModelSpec('default', label, str(configured), '', cfg.llm_backend)}
    catalog.update(canonical)
    return catalog
