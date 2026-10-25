"""Build local figure regions without rebuilding embeddings or loading Qwen."""
import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, REPO_ROOT
from src.figures import build_figure_catalog


def main():
    parser = argparse.ArgumentParser(description='建立手册局部配图与操作步骤关联')
    parser.add_argument('--source', action='append', help='仅建立指定 PDF；默认处理全部手册')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    cfg = load_config()
    payload = build_figure_catalog(cfg.data_dir, args.output or cfg.index_dir,
                                  REPO_ROOT / 'data' / 'figure_annotations.json', args.source)
    print(f"配图目录完成：{len(payload['documents'])} 份手册，{len(payload['figures'])} 个区域，"
          f"{len(payload['review_pages'])} 个扫描/无文字页面待确认，{len(payload['errors'])} 个解析或标注问题。")
    return 1 if payload['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
