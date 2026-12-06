"""Offline PDF figure regions and conservative, step-grounded associations.

Coordinates are unrotated PDF points. The language model never supplies a path
or bounding box. Uncertain pages retain their original-page viewer instead.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import threading

logger = logging.getLogger(__name__)
SCHEMA_VERSION = 1


def normalize(text):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', str(text).lower())


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _id(*values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()[:24]


def _bounds(page):
    return page.rect * page.derotation_matrix


def _valid_rect(values, page):
    import pymupdf
    try:
        rect = pymupdf.Rect(values)
        bounds = _bounds(page)
        if not rect.is_valid or rect.is_empty or not bounds.contains(rect):
            return None
        if rect.width < 8 or rect.height < 8:
            return None
        return rect
    except (ValueError, TypeError):
        return None


def _clean_step(text):
    return re.sub(r'^\s*(?:[•●\-*]\s*|(?:步骤\s*)?\d+(?:[.．、)](?!\d)\s*|\s+))', '', text).strip()


def _text_blocks(page):
    """Keep wrapped instructions together, but separate columns merged by PDF blocks."""
    import pymupdf
    result = []
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    for block in page.get_text('dict', flags=flags)['blocks']:
        group = None
        for line in block.get('lines', []):
            text = ''.join(span['text'] for span in line['spans']).strip()
            if not text:
                continue
            rect = pymupdf.Rect(line['bbox'])
            if group is not None:
                previous, parts = group
                overlap = max(0, min(previous.x1, rect.x1) - max(previous.x0, rect.x0))
                wrapped = (rect.y0 > previous.y0 + 2 and rect.y0 - previous.y1 < max(12, rect.height) and
                           overlap / max(1, min(rect.width, previous.width)) > .5 and
                           abs(rect.x0 - previous.x0) < max(12, previous.width * .15) and
                           not re.match(r'^(?:步骤\s*)?\d+[.．、)\s]', text))
                if wrapped:
                    # PyMuPDF's rectangle union returns a new Rect. Updating
                    # only this local name left the group's bbox at its first
                    # line while its text accumulated all following lines.
                    group = (previous | rect, parts)
                    parts.append(text)
                    continue
                result.append((previous, '\n'.join(parts)))
            group = (rect, [text])
        if group is not None:
            result.append((group[0], '\n'.join(group[1])))
    return result


def _anchor_for(rect, blocks):
    """Prefer a nearby instruction above the image, or an inline icon's line."""
    if rect.width <= 55 and rect.height <= 55:
        inline = []
        for b, text in blocks:
            vertical = max(0, min(rect.y1, b.y1) - max(rect.y0, b.y0))
            gap = max(rect.x0 - b.x1, b.x0 - rect.x1, 0)
            if (vertical > min(rect.height, b.height) * .4 and gap < 12 and
                    b.height < 60 and len(normalize(text)) >= 3):
                inline.append((b, text))
        if inline:
            import pymupdf
            inline.sort(key=lambda item: item[0].x0)
            bbox = pymupdf.Rect(rect)
            for b, _ in inline:
                bbox |= b
            text = ' '.join(t for _, t in inline)
            if len(normalize(text)) >= 9:
                return text, bbox, text
    candidates = []
    for block in blocks:
        b, text = block
        if len(normalize(text)) < 9 or re.search(r'copyright|版权所有', text, re.I):
            continue
        overlap = max(0, min(rect.x1, b.x1) - max(rect.x0, b.x0))
        aligned = overlap / max(1, min(rect.width, b.width))
        if aligned < .45:
            continue
        vertical = max(0, min(rect.y1, b.y1) - max(rect.y0, b.y0))
        if vertical > rect.height * .35 and b.height < max(65, rect.height * 2):
            score = -25 + abs((b.y0 + b.y1 - rect.y0 - rect.y1) / 2)
        elif b.y1 <= rect.y0 + 3:
            gap = max(0, rect.y0 - b.y1)
            if gap > 110:
                continue
            score = gap + (1 - aligned) * 20
        else:
            continue
        candidates.append((score, text, b))
    if not candidates:
        return None
    _, text, bbox = min(candidates, key=lambda item: item[0])
    context = text.strip()
    # A paragraph may describe recording duration and then USB export. The
    # illustration below it belongs to the final instruction, not every fact.
    if bbox.y1 <= rect.y0 + 3:
        sentences = [s.strip() for s in re.split(r'(?<=[。！？])\s*|(?<=[.!?])\s+(?=[A-Z])', context)
                     if len(normalize(_clean_step(s))) >= 9]
        if sentences:
            text = sentences[-1]
    return text.strip(), bbox, context


def _expand_labels(rect, blocks, bounds):
    import pymupdf
    expanded = pymupdf.Rect(rect)
    labels = set()
    for b, text in blocks:
        if not 1 <= len(normalize(text)) <= 12 or b.width > rect.width * .9:
            continue
        vertical = max(0, min(rect.y1, b.y1) - max(rect.y0, b.y0))
        gap = max(rect.x0 - b.x1, b.x0 - rect.x1, 0)
        if vertical > min(rect.height, b.height) * .5 and gap <= 24:
            expanded |= b
            labels.add(tuple(b))
    crop = (expanded + (-5, -5, 5, 5)) & bounds
    # Padding must not leave clipped fragments of the adjacent instruction.
    for b, text in blocks:
        if not normalize(text) or tuple(b) in labels:
            continue
        overlap = max(0, min(rect.x1, b.x1) - max(rect.x0, b.x0))
        if overlap / max(1, min(rect.width, b.width)) < .4:
            continue
        if b.y1 <= rect.y0 and crop.y0 < b.y1:
            crop.y0 = b.y1 + .5
        if b.y0 >= rect.y1 and crop.y1 > b.y0:
            crop.y1 = b.y0 - .5
    return crop


def _strip_geometry(rect, bounds):
    return (rect.width >= bounds.width * .45 and rect.width / max(rect.height, 1) >= 6 and
            rect.height <= min(48, bounds.height * .09))


def _decorative_strip(page, rect, kind, drawings=None):
    """Recognize a PDF heading band, not merely a wide figure.

    Automatic vector clustering also finds filled chapter-title rectangles.
    Require both their simple drawing structure and heading-like actual text;
    a wide diagram with inner paths, a raster, or a reviewed crop stays usable.
    """
    if kind != 'vector' or not _strip_geometry(rect, _bounds(page)):
        return False
    import pymupdf
    if any((pymupdf.Rect(item['bbox']) & rect).get_area() > 4 for item in page.get_image_info()):
        return False
    paths=[path for path in (drawings if drawings is not None else page.get_drawings())
           if (path['rect'] & rect).get_area() > 1]
    if not paths or len(paths)>3:
        return False
    # A single filled backdrop (or a few stacked bands), not a connector,
    # illustrated control, waveform, or a box with internal drawing details.
    if any(not path.get('fill') or not path.get('items') or
           any(item[0]!='re' for item in path['items']) or
           path['rect'].width < rect.width * .85 or path['rect'].height > 40 for path in paths):
        return False
    text=page.get_text(clip=rect).strip()
    if not text:
        return True
    if len(normalize(text))>55 or re.search(r'[。！？!?；;]',text):
        return False
    return bool(re.match(r'^(?:\d+(?:[.．]\d+)*(?:[.．、)]|\s)|第.{1,12}[章节]|[一二三四五六七八九十]+[、．])',text))


def _candidates(page):
    import pymupdf
    bounds = _bounds(page)
    # Exclude image payloads from text extraction, including full-page scans.
    blocks = _text_blocks(page)
    regions = [(pymupdf.Rect(info['bbox']), 'raster') for info in page.get_image_info()]
    drawings = page.get_drawings()
    if drawings:
        regions += [(rect, 'vector') for rect in page.cluster_drawings(drawings=drawings)]
    retained = []
    for rect, kind in sorted(regions, key=lambda item: -item[0].get_area()):
        rect = rect & bounds
        area = rect.get_area()
        # Do not label a whole scanned page, a page border, or a tiny bullet as a figure.
        if rect.width < 18 or rect.height < 16 or area < 280 or area > bounds.get_area() * .68:
            continue
        if any((rect & old).get_area() / max(area, 1) > .85 for old, _ in retained):
            continue
        retained.append((rect, kind))
    result = []
    for rect, kind in retained:
        if _decorative_strip(page,rect,kind,drawings):
            continue
        anchor = _anchor_for(rect, blocks)
        if anchor is None:
            continue
        text, text_rect, context = anchor
        crop = _expand_labels(rect, blocks, bounds)
        if (min(rect.y1, text_rect.y1) - max(rect.y0, text_rect.y0) > rect.height * .35 and
                text_rect.width > rect.width * 2):
            # Inline button icons need the complete instruction line, not clipped letters.
            crop |= (text_rect + (-2, -2, 2, 2)) & bounds
        result.append({'bbox': [round(v, 2) for v in crop], 'kind': kind,
                       'visual_bbox':[round(v,2) for v in rect],
                       'inline_control':rect.width<=55 and rect.height<=55 and .4<=rect.width/max(rect.height,1)<=2.5,
                       'step_text': text, 'context_text': context, 'anchor_bbox': [round(v, 2) for v in text_rect],
                       'caption': re.sub(r'\s+', ' ', _clean_step(text))[:100],
                       'section': '', 'reviewed': False})
    return _merge_inline_regions(page,result,blocks)


def _merge_inline_regions(page,figures,blocks):
    """Keep one complete instruction with its controls, not overlapping strips.

    Large diagrams and reviewed regions are not grouped by this heuristic.
    Unreviewed thin raster strips without an actual control/diagram fall back
    to the original page, where all labels and neighbouring context survive.
    """
    import pymupdf
    groups=[]
    for figure in figures:
        rect=pymupdf.Rect(figure['bbox'])
        inline=rect.height<=72 and (rect.width/max(rect.height,1)>=4 or figure.get('inline_control'))
        group=None
        if inline:
            for candidate in groups:
                if not candidate['inline']:continue
                old=candidate['rect']
                vertical=max(0,min(rect.y1,old.y1)-max(rect.y0,old.y0))
                overlap=(rect & old).get_area()/max(1,min(rect.get_area(),old.get_area()))
                if vertical/min(rect.height,old.height)>.45 and overlap>.12:
                    group=candidate;break
        if group is None:groups.append({'rect':rect,'items':[figure],'inline':inline})
        else:group['rect']|=rect;group['items'].append(figure)
    result=[]
    for group in groups:
        items=group['items'];rect=group['rect']
        if len(items)>1:
            first=max(items,key=lambda f:len(normalize(f['step_text'])))
            # Recover the complete native line/paragraph at the union, including
            # the words between play/pause/stop symbols. No OCR guess is added.
            anchors=[(b,t) for b,t in blocks if (b & rect).get_area()/max(1,b.get_area())>.7]
            context=' '.join(t for b,t in sorted(anchors,key=lambda bt:(round(bt[0].y0/8),bt[0].x0)))
            if len(normalize(context))<len(normalize(first['step_text'])):context=first['step_text']
            # A comma-ended control line continues below the symbols. Include
            # its complete wrapped sentence instead of clipping the next line's
            # first pixels into the bottom edge of the crop.
            if context.rstrip().endswith(('，',',','、')):
                following=[(b,t) for b,t in blocks if b.y0>=rect.y1-3 and b.y0-rect.y1<=12
                           and max(0,min(b.x1,rect.x1)-max(b.x0,rect.x0))/max(1,b.width)>.7
                           and not re.match(r'^(?:\d+[.．、)\s]|[•●])',t)]
                if following:
                    box,text=min(following,key=lambda bt:bt[0].y0)
                    if text.rstrip().endswith(('。','！','？','.','!','?')):
                        rect|=(box+(-2,-2,2,2)) & _bounds(page)
                        context+=' '+text
            first={**first,'bbox':[round(v,2) for v in rect],'step_text':context,'context_text':context,
                   'caption':re.sub(r'\s+',' ',_clean_step(context))[:100],
                   'inline_control':any(f.get('inline_control') for f in items),'component_count':len(items)}
        else:first=items[0]
        visual=pymupdf.Rect(first.get('visual_bbox',first['bbox']))
        thin_raster=(first['kind']=='raster' and rect.width/max(rect.height,1)>=8 and rect.height<=48
                     and not first.get('inline_control') and visual.width/max(visual.height,1)>=6)
        if thin_raster:continue
        result.append(first)
    return result


def _scanned_candidates(page,ocr_boxes):
    """Find diagram components in scanned panels, anchored by actual OCR text.

    OCR boxes are in PDF points. Text-heavy panels, page borders and full-page
    scans are excluded. The same exact-step association guard applies later.
    """
    if not ocr_boxes:return []
    import cv2
    import numpy as np
    import pymupdf
    pix=page.get_pixmap(matrix=pymupdf.Matrix(2,2),colorspace=pymupdf.csGRAY)
    gray=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
    mask=(gray<95).astype('uint8')*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    blocks=[];group=None
    for x0,y0,x1,y1,text in sorted(ocr_boxes,key=lambda b:(round(b[1]/10),b[0])):
        rect=pymupdf.Rect(x0,y0,x1,y1)
        if group is not None and abs(rect.x0-group[0].x0)<18 and 0<=rect.y0-group[0].y1<12 and not re.match(r'^(?:\d+[.、． ]|[①②③④⑤⑥⑦⑧⑨•●])',text):
            group[0]|=rect;group[1]+='\n'+text
        else:
            if group is not None:blocks.append(tuple(group))
            group=[rect,text]
    if group is not None:blocks.append(tuple(group))
    result=[];bounds=_bounds(page)
    for contour in sorted(contours,key=cv2.contourArea,reverse=True):
        x,y,w,h=cv2.boundingRect(contour);rect=pymupdf.Rect(x/2,y/2,(x+w)/2,(y+h)/2)
        if rect.width<38 or rect.height<25 or rect.get_area()<1200 or rect.get_area()>bounds.get_area()*.55:continue
        text_area=sum((rect & pymupdf.Rect(b[:4])).get_area() for b in ocr_boxes)
        if text_area/rect.get_area()>.35:continue
        if any((rect & pymupdf.Rect(old['bbox'])).get_area()/rect.get_area()>.8 for old in result):continue
        anchor=_anchor_for(rect,blocks)
        if anchor is None:continue
        text,text_rect,context=anchor
        crop=(rect+(-4,-4,4,4)) & bounds
        result.append({'bbox':[round(v,2) for v in crop],'kind':'scan_diagram',
            'step_text':text,'context_text':context,'anchor_bbox':[round(v,2) for v in text_rect],
            'caption':re.sub(r'\s+',' ',_clean_step(text))[:100], 'section':'','reviewed':False})
    return result


def build_figure_catalog(data_dir, index_dir, annotations_path=None, sources=None):
    """Index regions, not rendered images; rendering is lazy and source-verified."""
    import pymupdf
    data_dir, index_dir = Path(data_dir), Path(index_dir)
    annotations = {}
    if annotations_path and Path(annotations_path).is_file():
        annotations = json.loads(Path(annotations_path).read_text(encoding='utf-8')).get('documents', {})
    figures, documents, review_pages, errors = [], {}, [], []
    ocr_geometry={}
    for cache in sorted((index_dir/'ocr').glob('*.json'),key=lambda p:p.stat().st_mtime_ns):
        try:
            item=json.loads(cache.read_text(encoding='utf-8'))
            if item.get('boxes') and item.get('source'):
                ocr_geometry[(item['source'],item['page_no'])]=item
        except (OSError,ValueError,KeyError):continue
    paths = sorted(data_dir.glob('*.pdf'))
    if sources is not None:
        paths = [p for p in paths if p.name in set(sources)]
    for path in paths:
        digest = file_sha256(path)
        stat = path.stat()
        documents[path.name] = {'sha256': digest, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        annotation = annotations.get(path.name, {})
        if annotation and annotation.get('sha256') != digest:
            errors.append({'source': path.name, 'reason': 'reviewed_regions_source_changed'})
            annotation = {}
        reviewed = defaultdict(list)
        for region in annotation.get('regions', []):
            reviewed[region['page_no']].append(region)
        before = len(figures)
        with pymupdf.open(path) as pdf:
            documents[path.name]['pages'] = len(pdf)
            for page in pdf:
                number = page.number + 1
                # A complex page should not prevent other manuals being indexed.
                try:
                    automatic = _candidates(page)
                    geometry=ocr_geometry.get((path.name,number),{})
                    if geometry.get('size')==stat.st_size and geometry.get('mtime_ns')==stat.st_mtime_ns:
                        automatic += _scanned_candidates(page,geometry['boxes'])
                except Exception as exc:
                    logger.warning('配图区域解析失败 %s p%d: %s', path.name, number, type(exc).__name__)
                    automatic = []
                    errors.append({'source': path.name, 'page_no': number, 'reason': type(exc).__name__})
                confirmed = []
                for item in reviewed[number]:
                    rect = _valid_rect(item.get('bbox'), page)
                    text_page = item.get('text_page_no', number)
                    if rect is None or not 1 <= text_page <= len(pdf) or len(normalize(item.get('step_text', ''))) < 6:
                        errors.append({'source': path.name, 'page_no': number, 'reason': 'invalid_reviewed_region'})
                        continue
                    confirmed.append({**item, 'bbox': [round(v, 2) for v in rect],
                                      'kind': 'reviewed_region', 'reviewed': True})
                # A reviewed region supersedes overlapping automatic candidates.
                if confirmed:
                    automatic = [f for f in automatic if not any(
                        (pymupdf.Rect(f['bbox']) & pymupdf.Rect(r['bbox'])).get_area() /
                        max(1, min(pymupdf.Rect(f['bbox']).get_area(), pymupdf.Rect(r['bbox']).get_area())) > .5
                        for r in confirmed)]
                regions = confirmed + automatic
                if not confirmed and len(normalize(page.get_text())) < 10:
                    review_pages.append({'source': path.name, 'page_no': number,
                                         'reason': 'scanned_or_textless_page_needs_review'})
                for region in regions:
                    text_page = region.get('text_page_no', number)
                    figure = {**region, 'source': path.name, 'page_no': number, 'text_page_no': text_page,
                              'document_sha256': digest, 'document_id': digest[:24],
                              'coordinate_system': 'pdf_points_unrotated'}
                    figure['id'] = _id(SCHEMA_VERSION, digest, number, figure['bbox'])
                    figure['step_id'] = _id(digest, text_page, normalize(_clean_step(figure['step_text'])))
                    figures.append(figure)
        logger.info('配图目录 %s: %d 个区域', path.name, len(figures) - before)
    target = index_dir / 'figures' / 'catalog.json'
    previous = json.loads(target.read_text(encoding='utf-8')) if target.is_file() else {}
    if sources is not None and target.is_file():
        untouched = set(previous.get('documents', {})) - set(sources)
        documents.update({s: d for s, d in previous.get('documents', {}).items() if s in untouched})
        figures.extend(f for f in previous.get('figures', []) if f['source'] in untouched)
        review_pages.extend(p for p in previous.get('review_pages', []) if p['source'] in untouched)
        errors.extend(e for e in previous.get('errors', []) if e['source'] in untouched)
    figures.sort(key=lambda f: (f['source'], f['page_no'], f['bbox'][1], f['bbox'][0], f['id']))
    payload = {'schema_version': SCHEMA_VERSION, 'documents': documents, 'figures': figures,
               'review_pages': review_pages, 'errors': errors}
    # Existing conversations keep their original crop IDs after a reviewed
    # region supersedes an automatic candidate. Old crops are renderable only;
    # new answers associate with the current active catalog.
    active_ids={f['id'] for f in figures}
    legacy={f['id']:f for f in previous.get('legacy_figures',[])+previous.get('figures',[])
            if f['id'] not in active_ids and f.get('document_sha256')==documents.get(f['source'],{}).get('sha256')}
    payload['legacy_figures']=list(legacy.values())
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(target)
    return payload


def _match_step(step, answer, reviewed=False):
    """Require a substantial original instruction, not shared generic keywords."""
    # A manually reviewed short instruction may be shorter than an automatic
    # anchor. Require its entire answer line exactly, rather than a substring
    # that could be part of another operation on this page.
    short=normalize(_clean_step(step))
    if reviewed and 6<=len(short)<9:
        for line in answer.splitlines():
            line=re.sub(r'\[\d+\]','',line)
            if normalize(_clean_step(line))==short:return normalize(answer).find(short)
    answer = normalize(answer)
    for sentence in re.split(r'[。！？；]+', step):
        key = normalize(_clean_step(sentence))
        if len(key) >= 9 and key in answer:
            return answer.find(key)
    # Some PDFs wrap a sentence in the middle of a word or instruction.
    key = normalize(_clean_step(step))
    if len(key) >= 9 and key in answer:
        return answer.find(key)
    return None


class FigureIndex:
    def __init__(self, data_dir, index_dir):
        self.data_dir, self.index_dir = Path(data_dir), Path(index_dir)
        self.figures, self.by_page, self.documents = {}, defaultdict(list), {}
        self._verified, self._lock = {}, threading.RLock()
        self._decorations = {}
        self.error = ''
        path = self.index_dir / 'figures' / 'catalog.json'
        if not path.exists():
            self.error = 'catalog_missing'
            return
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload['schema_version'] != SCHEMA_VERSION:
                raise ValueError('unsupported figure schema')
            self.documents = payload['documents']
            active_ids={f['id'] for f in payload['figures']}
            for figure in payload['figures']+payload.get('legacy_figures',[]):
                rect = figure['bbox']
                if (Path(figure['source']).name != figure['source'] or
                        not re.fullmatch(r'[0-9a-f]{24}', figure['id']) or
                        figure['source'] not in self.documents or len(rect) != 4 or
                        not all(math.isfinite(v) for v in rect) or rect[0] >= rect[2] or rect[1] >= rect[3] or
                        not isinstance(figure['step_text'], str) or not isinstance(figure['caption'], str) or
                        figure['document_sha256'] != self.documents[figure['source']]['sha256'] or
                        not isinstance(figure['reviewed'], bool)):
                    raise ValueError('invalid figure identity')
                self.figures[figure['id']] = figure
                if figure['id'] in active_ids:
                    self.by_page[(figure['source'], figure['text_page_no'])].append(figure)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception('配图目录不可用，保留手册原页入口')
            self.figures, self.by_page, self.documents = {}, defaultdict(list), {}
            self.error = 'catalog_invalid'

    def current(self, source):
        doc = self.documents.get(source)
        if doc is None or Path(source).name != source:
            return False
        path = self.data_dir / source
        try:
            stat = path.stat()
        except OSError:
            return False
        signature = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            cached = self._verified.get(source)
            if cached and cached[:2] == signature:
                return cached[2]
            try:
                valid = stat.st_size == doc['size'] and file_sha256(path) == doc['sha256']
            except OSError:
                return False
            self._verified[source] = (*signature, valid)
            return valid

    def associate(self, source, page_no, answer, citation):
        if not answer or not self.current(source):
            return []
        # A figure must support this citation's answer, not a different paragraph.
        cited = '\n'.join(line for line in answer.splitlines() if citation in
                          [int(n) for n in re.findall(r'\[(\d+)\]', line)])
        if not cited:
            return []
        matches = []
        for figure in self.by_page.get((source, page_no), []):
            position = _match_step(figure['step_text'], cited,figure['reviewed'])
            if position is not None and not self._is_decoration(figure):
                matches.append((position, figure))
        matches.sort(key=lambda item: (item[0], not item[1]['reviewed'], item[1]['bbox'][1], item[1]['bbox'][0]))
        unique=[]
        for position,figure in matches:
            x0,y0,x1,y1=figure['bbox'];area=(x1-x0)*(y1-y0)
            duplicate=False
            for _,old in unique:
                a,b,c,d=old['bbox']
                overlap=max(0,min(x1,c)-max(x0,a))*max(0,min(y1,d)-max(y0,b))
                if overlap/max(1,min(area,(c-a)*(d-b)))>.7:
                    duplicate=True;break
            if not duplicate:unique.append((position,figure))
        return [{**figure, 'citation': citation, 'association': 'answer_step_match'} for _, figure in unique[:4]]

    def _is_decoration(self,figure):
        """Apply the current filter to old catalogs without rebuilding the index."""
        if figure['reviewed'] or figure.get('kind')!='vector':
            return False
        key=(figure['id'],figure['document_sha256'])
        with self._lock:
            if key in self._decorations:
                return self._decorations[key]
            import pymupdf
            try:
                with pymupdf.open(self.data_dir/figure['source']) as pdf:
                    if not 1<=figure['page_no']<=len(pdf):return True
                    page=pdf[figure['page_no']-1]
                    rect=_valid_rect(figure['bbox'],page)
                    decoration=rect is None or _decorative_strip(page,rect,figure.get('kind'))
            except Exception:
                # Unverifiable automatic crops retain the original-page link.
                logger.warning('无法核对自动配图内容 %s p%s',figure['source'],figure['page_no'],exc_info=True)
                return True
            self._decorations[key]=decoration
            return decoration

    def get(self, figure_id, source):
        figure = self.figures.get(figure_id)
        if figure is None or figure['source'] != source or not self.current(source):
            return None
        return figure

    def render(self, figure_id, source, dpi=200):
        import pymupdf
        figure = self.get(figure_id, source)
        if figure is None:
            return None
        out = self.index_dir / 'figures' / 'images' / f'{figure_id}-{dpi}.png'
        with self._lock:
            if out.exists():
                return out
            with pymupdf.open(self.data_dir / source) as pdf:
                if not 1 <= figure['page_no'] <= len(pdf):
                    return None
                page = pdf[figure['page_no']-1]
                rect = _valid_rect(figure['bbox'], page)
                if rect is None:
                    return None
                pix = page.get_pixmap(dpi=dpi, clip=rect * page.rotation_matrix, alpha=False)
                out.parent.mkdir(parents=True, exist_ok=True)
                temporary = out.with_suffix('.tmp')
                temporary.write_bytes(pix.tobytes('png'))
                temporary.replace(out)
        return out
