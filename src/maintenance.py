"""Validate knowledge revisions before serving answers from persisted indexes."""
import hashlib
import json


class IndexRevisionError(RuntimeError):
    pass


def verify_index_sources(cfg):
    path=cfg.index_dir/'manifest.json'
    if not path.is_file():return
    if (cfg.index_dir/'.building').exists():
        raise IndexRevisionError('知识库正在重建，请等待建库完成后启动。')
    manifest=json.loads(path.read_text(encoding='utf-8'))
    expected={row['name']:row for row in manifest.get('files',[])}
    if not expected:return
    actual={p.name:p for p in cfg.data_dir.glob('*.pdf')}
    changed=set(actual)^set(expected)
    catalog_path=cfg.index_dir/'figures/catalog.json'
    documents=json.loads(catalog_path.read_text(encoding='utf-8')).get('documents',{}) if catalog_path.is_file() else {}
    for name in set(actual)&set(expected):
        stat=actual[name].stat();row=expected[name]
        digest=row.get('sha256') or documents.get(name,{}).get('sha256')
        if digest:
            h=hashlib.sha256()
            with actual[name].open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
            if h.hexdigest()!=digest:changed.add(name)
        elif stat.st_size!=row['size'] or stat.st_mtime_ns!=row['mtime_ns']:
            changed.add(name)
    if changed:
        names='、'.join(sorted(changed)[:4])
        raise IndexRevisionError('手册与知识库版本不一致，请停止服务并重新建库。变更文件：'+names)
