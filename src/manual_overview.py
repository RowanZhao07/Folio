"""Navigate the manual's own introductory chapters before ranking individual facts."""
import re
import json

from .chunker import Chunk
from .tokenizer import join_pdf_lines


# A page can start with a product introduction and end with a numbered diagram.
# Parse the former even if the latter makes the page look like a contents page.
INTRO = re.compile(r'^(?:\d+(?:\.\d+)*\s*)?(?:(?:产品|设备|整机)(?:概述|简介|介绍|特点|特色)|'
                   r'功能亮点|(?:了解.{0,45})?亮点功能|功能概览|产品与功能简介)$')
BOUNDARY = re.compile(r'^(?:认识.{2,45}|部件介绍|外观介绍|配件|使用须知|首次使用|\d+[.、)\s]|[•●])')
PROCEDURE = re.compile(r'^(?:点击|打开|选择|长按|按下|请|详细操作|如果|若要|在.{1,30}(?:点击|选择))')
LEGAL = re.compile(r'商标|版权所有|法律声明|免责声明|https?://|www\.', re.I)


def indexed_overviews(data_dir, pages):
    """Resolve editorial locators against this exact corpus, never store answers."""
    path = data_dir.parent / 'overview_sections.json' if data_dir else None
    if not path or not path.is_file():
        return {}
    library = {}
    for source, entries in json.loads(path.read_text('utf8')).items():
        chunks = []
        for entry in entries:
            page = entry['page']
            raw = pages.get((source, page), '')
            offsets = [i for i, ch in enumerate(raw) if not ch.isspace()]
            compact = ''.join(raw[i] for i in offsets)
            start = compact.find(entry['start'])
            end = compact.find(entry['end'], start)
            if start < 0 or end < 0:
                break  # A different edition must rederive its own overview.
            passage = raw[offsets[start]:offsets[end + len(entry['end']) - 1] + 1]
            key = f'overview:{source}:{page}:{len(chunks)}'
            chunks.append(Chunk(key, join_pdf_lines(passage), source, page, entry['topic']))
        if chunks and len(chunks) == len(entries):
            library[source] = chunks
    return library


def introductory_units(pages, sources):
    """Return page-local evidence units in author order, including real user benefits."""
    chunks, units = [], []
    for (source, number), raw in sorted(pages.items()):
        if source not in sources:
            continue
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if any(re.fullmatch(r'目\s*[录次]|contents', line, re.I) for line in lines):
            continue
        intro = next((i for i, line in enumerate(lines) if INTRO.fullmatch(line)), None)
        if intro is None:
            continue
        title = lines[intro]
        # Keep paragraphs intact across PDF line wraps. Short standalone
        # subheadings label the following paragraph but are never facts alone.
        blocks, pending = [], ''
        for line in lines[intro + 1:]:
            if (not pending and BOUNDARY.match(line)) or LEGAL.search(line) or re.fullmatch(r'[\d. ]+', line):
                break
            if not pending and (len(line) <= 8 or INTRO.fullmatch(line)) and not re.search(r'[。！？：，；]', line):
                continue
            pending = join_pdf_lines(pending + '\n' + line)
            if re.search(r'[。！？]$', line):
                blocks.append(pending)
                pending = ''
        if '。' in pending:
            blocks.append(pending[:pending.rfind('。') + 1])
        chosen = []
        for block in blocks:
            sentences = [s for s in re.split(r'(?<=[。！？])', block) if len(s) >= 10 and not PROCEDURE.match(s)]
            if not sentences or re.search(r'本章主要|参考.{0,8}章节|如下图|如图所示', sentences[0]):
                continue
            # One idea per paragraph; only add a second sentence when short.
            excerpt = sentences[0]
            if len(sentences) > 1 and len(excerpt + sentences[1]) <= 105 and not re.search(r'配件|配对|背夹|长按|点击|佩戴|设置中', sentences[1]):
                excerpt += sentences[1]
            if excerpt not in chosen:
                chosen.append(excerpt)
            if len(chosen) == 3:
                break
        if not chosen:
            continue
        key = f'introduction:{source}:{number}'
        chunks.append(Chunk(key, '\n'.join(chosen), source, number, title))
        for passage in chosen:
            units.append(dict(id=len(units)+1, citation=len(chunks), text=passage,
                              title=title, section=key, procedure=False, focused=True,
                              required=True, introductory=True))
        if len(units) >= 2:
            break
    return chunks, units


def chapter_catalog(sources, data_dir, sections):
    """Bookmarks preserve author vocabulary; inferred sections also work for scans."""
    library = {}
    for source in sources:
        entries = []
        if data_dir and (data_dir / source).is_file():
            import pymupdf
            try:
                with pymupdf.open(data_dir / source) as pdf:
                    entries = [(title, page) for _, title, page in pdf.get_toc() if page > 0]
            except (OSError, RuntimeError, ValueError):
                pass
        entries.extend((s.title, s.fragments[0][0]) for s in sections if s.source == source)
        chapters = []
        seen = set()
        for title, page in entries:
            title = re.sub(r'^(?:第\s*\d+\s*章|\d+(?:\.\d+)*\.?)(?:\s+|(?=[\u4e00-\u9fff]))', '', title.strip()).strip()
            if not 2 <= len(title) <= 40 or not re.search(r'[\u4e00-\u9fff]', title):
                continue
            if re.search(r'版权|目录|阅读提示|法律|提示语|联系方式|免责声明|符号说明|维修中心|教学视频|用户手册|随机附件|警示标识', title):
                continue
            key = (re.sub(r'\s+', '', title), page)
            if key not in seen:
                chapters.append((source, page, title))
                seen.add(key)
        library[source] = chapters
    return library


def chapter_passage(chapter, pages):
    """A heading is a locator. Only read body text anchored on the named page."""
    source, page, title = chapter
    raw = pages.get((source, page), '')
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    normalize = lambda text: re.sub(r'[\s.\-]', '', text).lower()
    start = next((i for i, line in enumerate(lines) if normalize(line).endswith(normalize(title))), None)
    if start is None:
        return ''
    body = ''
    for line in lines[start + 1:]:
        if re.fullmatch(r'\d+[.、)]', line):
            continue
        if LEGAL.search(line) or re.match(r'^[•●]', line) or re.fullmatch(r'[\d. ]+', line):
            break
        if not body and len(line) < 8 and not re.search(r'[。，]', line):
            continue
        if body.endswith('。') and not re.search('[，。；]', line) and len(line) < 20:
            break
        body = join_pdf_lines(body + '\n' + line)
        if len(body) >= 240:
            break
    sentences = re.findall(r'[^。！？]*[。！？]', body)
    return ''.join(sentences[:3]) if sentences else ''


def goal_question(question):
    # Open-ended application questions invite navigation across features.
    return bool(re.search(r'(?:适合|有什么.{0,5}能帮|能帮.{0,8}(?:做|拍|录)|有什么办法|怎么才能|'
                          r'我想.{2,30}(?:该用|用什么|用哪个|有什么|能不能)|'
                          r'一个人.{1,16}(?:拍|录)|边.{1,8}边.{1,8}(?:拍|录)|有没有.{0,10}(?:模式|办法))', question))
