"""PDF table evidence with explicit row/column identity, including cached OCR.

Cells are projected into cited text only after geometry establishes their
relationship. Query/model text never supplies a value, label or rectangle.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import threading


def key(text):
    return re.sub(r'[^a-z0-9\u4e00-\u9fff]', '', str(text).lower())


def clean(text):
    return re.sub(r'\s+', ' ', text or '').strip()


def native_tables(page):
    """Use actual horizontal rules before a text-based table detector.

    A borderless troubleshooting table may have a vertically centred label.
    Splitting it at every text baseline assigns the label to the wrong answer.
    Repeated rule-segment junctions supply the missing column boundaries.
    """
    lines=[]
    for path in page.get_drawings():
        for item in path['items']:
            if item[0]=='l':
                a,b=item[1:]
                if abs(a.y-b.y)<.6 and abs(a.x-b.x)>page.rect.width*.12:
                    lines.append((min(a.x,b.x),max(a.x,b.x),(a.y+b.y)/2))
    levels=defaultdict(list)
    for x0,x1,y in lines:levels[round(y,1)].append((x0,x1))
    spans=defaultdict(list)
    for y,segments in levels.items():
        merged=[]
        for left,right in sorted(segments):
            if merged and left<=merged[-1][1]+1:merged[-1][1]=max(right,merged[-1][1])
            else:merged.append([left,right])
        for left,right in merged:spans[(round(left,1),round(right,1))].append(y)
    result=[]
    for (left,right),ys in spans.items():
        ys=sorted(set(ys))
        if len(ys)<4:continue
        joints=Counter(round(x,1) for x0,x1,y in lines if ys[0]-.5<=y<=ys[-1]+.5
                       for x in (x0,x1) if left+8<x<right-8)
        cuts=[left]+sorted(x for x,n in joints.items() if n>=len(ys)*.7)+[right]
        if not 3<=len(cuts)<=9:continue
        rows=[];cells=[]
        for top,bottom in zip(ys,ys[1:]):
            if bottom-top<7:continue
            row=[];boxes=[]
            for a,b in zip(cuts,cuts[1:]):
                box=(a+.6,top+.4,b-.6,bottom-.4)
                row.append(clean(page.get_text('text',clip=box,sort=True)))
                boxes.append([round(v,2) for v in box])
            rows.append(row);cells.append(boxes)
        if len(rows)>=3 and all(rows[0]):
            result.append({'rows':rows,'cells':cells,'bbox':[left,ys[0],right,ys[-1]],'method':'native_rules'})
    if result:return result
    # Closed grids and ordinary bordered tables already expose cell geometry.
    for table in page.find_tables().tables:
        rows=table.extract()
        if len(rows)<3 or not 2<=len(rows[0])<=8 or not all(rows[0]):continue
        boxes=[list(row.cells) for row in table.rows]
        if any(any(v is None for v in row) for row in boxes):continue
        result.append({'rows':[[clean(v) for v in row] for row in rows],
                       'cells':boxes,'bbox':list(table.bbox),'method':'native_grid'})
    return result


def ocr_tables(boxes,_split=True):
    """Recover repeated, aligned data rows; never infer a cell from reading order."""
    if not boxes:return []
    heights=sorted(b[3]-b[1] for b in boxes)
    height=heights[len(heights)//2]
    if _split:
        intervals=[]
        for left,right in sorted((b[0],b[2]) for b in boxes):
            if intervals and left<=intervals[-1][1]+2:intervals[-1][1]=max(right,intervals[-1][1])
            else:intervals.append([left,right])
        width=max(b[2] for b in boxes)-min(b[0] for b in boxes)
        gaps=[(b[0]-a[1],(a[1]+b[0])/2) for a,b in zip(intervals,intervals[1:])
              if b[0]-a[1]>max(height*3,width*.06)]
        if gaps:
            _,middle=max(gaps)
            left=[b for b in boxes if b[2]<middle];right=[b for b in boxes if b[0]>middle]
            divided=ocr_tables(left,False)+ocr_tables(right,False)
            if divided:return divided
    lines=[]
    for box in sorted(boxes,key=lambda b:((b[1]+b[3])/2,b[0])):
        cy=(box[1]+box[3])/2
        if lines and abs(cy-lines[-1][0])<max(2,height*.42):
            lines[-1][1].append(box)
        else:lines.append((cy,[box]))
    groups=[];group=[]
    for cy,items in lines:
        items=sorted(items,key=lambda b:b[0])
        numeric=sum(bool(re.search(r'\d',b[4])) for b in items)
        valid=3<=len(items)<=8 and numeric/len(items)>=.7
        if valid and group:
            previous=group[-1]
            valid=(len(items)==len(previous[1]) and cy-previous[0]<height*3 and
                   all(abs((a[0]+a[2]-b[0]-b[2])/2)<max(6,min(a[2]-a[0],b[2]-b[0])*.4)
                       for a,b in zip(items,previous[1])))
            if not valid:
                if len(group)>=2:groups.append(group)
                group=[]
                valid=3<=len(items)<=8 and numeric/len(items)>=.7
        if valid:group.append((cy,items))
        elif group:
            if len(group)>=2:groups.append(group)
            group=[]
    if len(group)>=2:groups.append(group)
    result=[]
    for group in groups:
        first=group[0][1]
        centers=[(b[0]+b[2])/2 for b in first]
        boundaries=[min(b[0] for _,row in group for b in row)-3]
        boundaries += [(a+b)/2 for a,b in zip(centers,centers[1:])]
        boundaries += [max(b[2] for _,row in group for b in row)+3]
        top=min(b[1] for b in first)
        headers=[];header_boxes=[]
        for left,right in zip(boundaries,boundaries[1:]):
            candidates=[b for b in boxes if top-height*4<=b[1] and b[3]<top+1 and
                        left<=(b[0]+b[2])/2<=right and b[2]-b[0]<(right-left)*1.65
                        and not re.search(r'\d',b[4])]
            if not candidates:break
            last=max(b[3] for b in candidates)
            selected=sorted([b for b in candidates if last-b[3]<=height*1.5],key=lambda b:b[1])
            headers.append(''.join(b[4] for b in selected))
            header_boxes.append([min(b[0] for b in selected),min(b[1] for b in selected),
                                 max(b[2] for b in selected),max(b[3] for b in selected)])
        if len(headers)!=len(first) or len(set(headers))!=len(headers):continue
        rows=[headers]+[[b[4] for b in items] for _,items in group]
        cells=[header_boxes]+[[list(b[:4]) for b in items] for _,items in group]
        result.append({'rows':rows,'cells':cells,'bbox':[boundaries[0],min(b[1] for b in header_boxes),
                       boundaries[-1],max(b[3] for b in group[-1][1])],'method':'ocr_aligned_cells'})
    return result


class PDFTableIndex:
    def __init__(self,data_dir,cache_dir):
        self.data_dir=Path(data_dir) if data_dir else None
        self.cache_dir=Path(cache_dir) if cache_dir else None
        self._ocr=None;self._tables={};self._lock=threading.RLock()

    def tables(self,source,page_no):
        if self.data_dir is None or Path(source).name!=source:return []
        path=self.data_dir/source
        if not path.is_file():return []
        stat=path.stat()
        signature=(source,page_no,stat.st_size,stat.st_mtime_ns)
        with self._lock:
            if signature in self._tables:return self._tables[signature]
            import pymupdf
            with pymupdf.open(path) as doc:
                if not 1<=page_no<=len(doc):return []
                page=doc[page_no-1]
                tables=native_tables(page) if len(page.get_text().strip())>=20 else []
                if not tables:
                    if self._ocr is None:
                        self._ocr={}
                        files=(self.cache_dir/'ocr').glob('*.json') if self.cache_dir else []
                        for cache in sorted(files,key=lambda p:p.stat().st_mtime_ns):
                            try:
                                data=json.loads(cache.read_text('utf-8'))
                                if data.get('boxes'):self._ocr[(data['source'],data['page_no'])]=data
                            except (OSError,ValueError,KeyError):continue
                    data=self._ocr.get((source,page_no),{})
                    if data.get('size')==stat.st_size and data.get('mtime_ns')==stat.st_mtime_ns:
                        tables=ocr_tables(data.get('boxes',[]))
            for table in tables:
                table['source']=source;table['page_no']=page_no
                table['source_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            self._tables[signature]=tables
            return tables

    def lookup(self,question,pages):
        """Select a literal row condition or error code, with its real headers."""
        q=key(question)
        code=re.search(r'(?:错误|报错|故障码|代码|error)\s*[:：-]?\s*([a-zA-Z]*\d+[a-zA-Z0-9]*)',question,re.I)
        quantities=re.findall(r'\d+(?:\.\d+)?\s*(?:杯(?:米)?|台|档|挡|级|伏|瓦|v|w|gb|bit)',question,re.I)
        if not code and not quantities:return []
        found=[];unresolved=[];matched_amounts=set();relevant_amounts=set()
        for source,page_no in list(dict.fromkeys(pages))[:8]:
            for table in self.tables(source,page_no):
                headers=table['rows'][0]
                labels=' '.join(key(row[0]) for row in table['rows'][1:])
                relevant_amounts.update(amount for amount in quantities
                    if re.sub(r'^[\d.]+','',key(amount)) in labels)
                selected=[]
                for n,row in enumerate(table['rows'][1:],1):
                    label=key(row[0])
                    row_code=re.search(r'(?:错误|故障|代码|error)\s*[:：-]?\s*([a-zA-Z]*\d+[a-zA-Z0-9]*)',row[0],re.I)
                    match=bool(code and row_code and key(code[1])==key(row_code[1]))
                    amount_matches=[amount for amount in quantities if re.search(r'(?<!\d)'+re.escape(key(amount)),label)]
                    match |= bool(amount_matches)
                    matched_amounts.update(amount_matches)
                    if match:selected.append(n)
                if not selected:
                    dimensions=[re.sub(r'^[\d.]+','',key(amount)) for amount in quantities]
                    labels=' '.join(key(row[0]) for row in table['rows'][1:])
                    relevant=any(d and d in labels for d in dimensions)
                    relevant |= bool(code and sum(bool(re.search(r'错误|故障|代码|error',row[0],re.I)) for row in table['rows'][1:])>=2)
                    if relevant:
                        unresolved.append({'text':'\n'.join(' | '.join(row) for row in table['rows']),
                            'title':'表格原页','source':source,'page_no':page_no,
                            'provenance':{'kind':'pdf_table_unresolved','method':table['method'],
                                'source_sha256':table['source_sha256'],'bbox':table['bbox'],
                                'requested_conditions':quantities or [code[0]]}})
                    continue
                for n in selected:
                    row=table['rows'][n]
                    # Only content read from cells is rendered. Header names
                    # make the relationship explicit for both model and user.
                    lines=[f'{headers[0]}：{row[0]}']
                    lines += [f'{header}：{value}' for header,value in zip(headers[1:],row[1:]) if value]
                    found.append({'text':'\n'.join(lines),'title':row[0],
                        'provenance':{'kind':'pdf_table','method':table['method'],
                            'source_sha256':table['source_sha256'],'bbox':table['bbox'],
                            'row_index':n,'headers':headers,'values':row,'cells':table['cells'][n],
                            'header_cells':table['cells'][0]},'source':source,'page_no':page_no})
        if found:
            missing=[a for a in quantities if a in relevant_amounts and a not in matched_amounts]
            if missing:
                for row in found:row['provenance']['unresolved_conditions']=missing
            return found
        return unresolved[:1]
