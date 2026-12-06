"""Cell geometry must determine table answers, never flattened OCR order."""
import json
import pymupdf
from src.tables import ocr_tables,PDFTableIndex


def cells():
    # Labels wrap across two lines, numbers are extracted in column order.
    boxes=[[10,10,45,20,'数量'],[65,10,90,20,'水量'],[110,5,145,14,'其余'],[110,15,145,24,'材料']]
    for n,(label,a,b) in enumerate([('2杯米','45g','各15g'),('3杯米','65g','各25g'),('4杯米','85g','各35g')]):
        y=30+n*17
        boxes += [[10,y,45,y+10,label],[65,y,90,y+10,a],[110,y,145,y+10,b]]
    return sorted(boxes,key=lambda b:(b[0],b[1]))


def test_ocr_headers_and_rows_follow_coordinates_not_json_order():
    tables=ocr_tables(cells())
    assert len(tables)==1
    assert tables[0]['rows'][0]==['数量','水量','其余材料']
    assert tables[0]['rows'][2]==['3杯米','65g','各25g']
    assert len(tables[0]['cells'][2])==3


def test_misaligned_numeric_lists_are_not_guessed_as_a_table():
    boxes=cells()
    for b in boxes:
        if b[1]==47:b[0]+=30;b[2]+=30
    assert not ocr_tables(boxes)


def test_scanned_table_lookup_keeps_exact_row_and_source_revision(tmp_path):
    data=tmp_path/'manuals';data.mkdir();cache=tmp_path/'index';(cache/'ocr').mkdir(parents=True)
    path=data/'Recipe.pdf'
    with pymupdf.open() as doc:doc.new_page(width=200,height=150);doc.save(path)
    stat=path.stat()
    (cache/'ocr/page.json').write_text(json.dumps({'source':path.name,'page_no':1,
        'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'boxes':cells()}),encoding='utf-8')
    rows=PDFTableIndex(data,cache).lookup('3杯米需要多少水和其余材料',[('Recipe.pdf',1)])
    assert len(rows)==1 and '65g' in rows[0]['text'] and '各25g' in rows[0]['text']
    assert '45g' not in rows[0]['text'] and '85g' not in rows[0]['text']
    provenance=rows[0]['provenance']
    assert provenance['method']=='ocr_aligned_cells' and len(provenance['source_sha256'])==64
    assert provenance['row_index']==2 and len(provenance['cells'])==3
    unknown=PDFTableIndex(data,cache).lookup('5杯米需要多少水',[('Recipe.pdf',1)])
    assert unknown and unknown[0]['provenance']['kind']=='pdf_table_unresolved'
    mixed=PDFTableIndex(data,cache).lookup('2杯米和5杯米分别用多少水',[('Recipe.pdf',1)])
    assert mixed[0]['provenance']['unresolved_conditions']==['5杯米']


def test_ruled_fault_row_keeps_its_centred_label_with_all_remedies(tmp_path):
    data=tmp_path/'manuals';data.mkdir();path=data/'Faults.pdf'
    with pymupdf.open() as doc:
        page=doc.new_page(width=500,height=400)
        # The column junction is real geometry even without vertical borders.
        for y in (30,55,125,195):
            page.draw_line((20,y),(170,y));page.draw_line((170,y),(480,y))
        page.insert_text((25,47),'Problem');page.insert_text((175,47),'Remedy')
        page.insert_text((25,95),'Error E17')
        page.insert_text((175,75),'Check the left latch.')
        page.insert_text((175,105),'Press the right filter firmly.')
        page.insert_text((25,160),'Error E18');page.insert_text((175,160),'Restart the unrelated motor.')
        doc.save(path)
    rows=PDFTableIndex(data,tmp_path/'index').lookup('报错E17，左侧和右侧应该检查什么',[('Faults.pdf',1)])
    assert len(rows)==1
    assert 'left latch' in rows[0]['text'] and 'right filter' in rows[0]['text']
    assert 'unrelated motor' not in rows[0]['text']
    unknown=PDFTableIndex(data,tmp_path/'index').lookup('报错E1怎么处理',[('Faults.pdf',1)])
    assert unknown[0]['provenance']['kind']=='pdf_table_unresolved'
    assert not any(r['provenance']['kind']=='pdf_table' for r in unknown)
