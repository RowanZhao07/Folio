"""Offline installation checks. No model inference, downloads or user-data reads."""
import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import os
from local_models import model_environment, cached_model_files

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from src.config import load_config
from src.maintenance import verify_index_sources,IndexRevisionError


def main():
    os.environ.update(model_environment())
    parser=argparse.ArgumentParser(description='检查Folio本机环境、手册、索引和模型文件')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args();cfg=load_config();checks=[]
    def add(name,ok,detail):checks.append({'name':name,'ok':bool(ok),'detail':detail})
    add('Python',sys.version_info>=(3,10),sys.version.split()[0])
    packages={'torch':'torch','transformers':'transformers','langgraph':'langgraph','fastapi':'fastapi',
        'uvicorn':'uvicorn','pymupdf':'pymupdf','sentence_transformers':'sentence-transformers',
        'chromadb':'chromadb','rapidocr_onnxruntime':'rapidocr-onnxruntime'}
    for module,package in packages.items():
        installed=importlib.util.find_spec(module) is not None
        try:version=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:version='not installed'
        add(package,installed,version)
    manifest_path=cfg.index_dir/'manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    names={p.name for p in cfg.data_dir.glob('*.pdf')}
    expected={item['name'] for item in manifest.get('files',[])}
    add('manuals',bool(names) and names==expected,f'{len(names)} manuals / {len(expected)} indexed')
    try:
        verify_index_sources(cfg)
        add('source revision',True,'source fingerprints match')
    except IndexRevisionError as exc:add('source revision',False,str(exc))
    add('index',manifest_path.is_file() and not (cfg.index_dir/'.building').exists(),str(cfg.index_dir))
    add('embedding token budget',0<manifest.get('max_chunk_tokens',0)<=manifest.get('embedding_max_tokens',512),
        {'max_chunk_tokens':manifest.get('max_chunk_tokens'),'limit':manifest.get('embedding_max_tokens')})
    add('figure catalog',(cfg.index_dir/'figures/catalog.json').is_file(),'figures/catalog.json')
    for name,model in [('generation weights',cfg.llm_model_path),('embedding weights',cfg.embedding_model)]:
        try:
            ok,detail=cached_model_files(model)
            add(name,ok,detail)
        except (OSError,ValueError) as exc:add(name,False,f'{model}: {type(exc).__name__}')
    result={'ok':all(c['ok'] for c in checks),'checks':checks}
    if args.json:print(json.dumps(result,ensure_ascii=False,indent=2))
    else:
        for item in checks:print(f"{'OK' if item['ok'] else 'FAIL'} {item['name']}: {item['detail']}")
    return 0 if result['ok'] else 1


if __name__=='__main__':raise SystemExit(main())
