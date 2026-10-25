"""Real PDF crops: operation isolation, image identity and source freshness."""
import json
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from src.agent import ProductDocAgent
from src.chunker import Chunk
from src.config import Config
from src.figures import FigureIndex, build_figure_catalog, file_sha256, _clean_step, _match_step
from src.indexer import BM25Index
from src.llm import BaseLLM
from src.loader import render_page_cached
from src.retriever import Retriever
from src.server import create_app

COVER = 'Open the cover and scan the device QR code.'
WATER = 'Pour clean water into the tank.'


def test_decimal_parameter_is_not_treated_as_a_step_number():
    instruction = '2.4GHz wireless networks are supported by this device.'
    assert _clean_step(instruction) == instruction
    assert _clean_step('2. ' + instruction) == instruction
    assert _match_step(instruction, instruction) == 0
    assert _match_step(instruction, instruction.replace('2.4GHz', '5GHz')) is None


@pytest.fixture
def diagrams(tmp_path):
    data, index = tmp_path / 'manuals', tmp_path / 'index'
    data.mkdir()
    path = data / 'Device_Manual.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_text((30, 35), '1. ' + COVER, fontsize=10)
        page.draw_rect((40, 55, 180, 125), color=(1, 0, 0), fill=(1, 0, 0))
        page.insert_text((280, 35), '2. ' + WATER, fontsize=10)
        page.draw_rect((285, 55, 440, 125), color=(0, 0, 1), fill=(0, 0, 1))
        pdf.save(path)
    payload = build_figure_catalog(data, index)
    assert not payload['errors']
    return data, index, path, FigureIndex(data, index)


def test_same_page_operations_do_not_share_figures(diagrams):
    _, _, path, figures = diagrams
    assert len(figures.figures) == 2
    selected = figures.associate(path.name, 1, COVER + ' [1]', 1)
    assert len(selected) == 1 and COVER in selected[0]['step_text']
    assert selected[0]['bbox'][2] < 280
    other = figures.associate(path.name, 1, WATER + ' [1]', 1)
    assert len(other) == 1 and other[0]['id'] != selected[0]['id']


def test_keywords_and_other_citations_do_not_create_associations(diagrams):
    _, _, path, figures = diagrams
    assert not figures.associate(path.name, 1, 'The device supports 2.4GHz WiFi. [1]', 1)
    assert not figures.associate(path.name, 1, COVER + ' [2]', 1)
    assert not figures.associate(path.name, 1, '', 1)
    assert not figures.associate(path.name, 99, COVER + ' [1]', 1)


def test_crop_is_local_and_ids_survive_rebuild(diagrams):
    data, index, path, figures = diagrams
    selected = figures.associate(path.name, 1, COVER + ' [1]', 1)[0]
    output = figures.render(selected['id'], path.name)
    image = pymupdf.Pixmap(output)
    assert image.width < 450 and image.height < 300
    red, green, blue = image.pixel(image.width // 2, image.height // 2)[:3]
    assert red > 240 and green < 20 and blue < 20
    rebuilt = build_figure_catalog(data, index)
    assert selected['id'] in {f['id'] for f in rebuilt['figures']}
    assert not figures.render(selected['id'], 'another.pdf')


def test_replaced_manual_cannot_serve_cached_old_figure(diagrams):
    data, index, path, figures = diagrams
    selected = figures.associate(path.name, 1, COVER + ' [1]', 1)[0]
    assert figures.render(selected['id'], path.name).exists()
    original_page = render_page_cached(path.name, 1, data, index)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_text((30, 50), 'A different manual revision.')
        path.write_bytes(pdf.tobytes())
    assert not figures.current(path.name)
    assert not figures.associate(path.name, 1, COVER + ' [1]', 1)
    assert figures.render(selected['id'], path.name) is None
    assert render_page_cached(path.name, 1, data, index) != original_page


def test_rotated_page_uses_the_correct_crop(diagrams):
    data, index, path, _ = diagrams
    with pymupdf.open(path) as pdf:
        pdf[0].set_rotation(90)
        changed = pdf.tobytes()
    path.write_bytes(changed)
    build_figure_catalog(data, index)
    figures = FigureIndex(data, index)
    selected = figures.associate(path.name, 1, COVER + ' [1]', 1)[0]
    image = pymupdf.Pixmap(figures.render(selected['id'], path.name))
    assert image.height > image.width
    assert image.pixel(image.width // 2, image.height // 2)[0] > 240
    assert image.pixel(image.width // 2, image.height // 2)[2] < 20


def test_scanned_page_requires_explicit_reviewed_region(tmp_path):
    data, index = tmp_path / 'manuals', tmp_path / 'index'
    data.mkdir()
    path = data / 'Scanned.pdf'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        pix.clear_with(230)
        page.insert_image(page.rect, stream=pix.tobytes('png'))
        pdf.save(path)
    automatic = build_figure_catalog(data, index)
    assert not automatic['figures'] and automatic['review_pages']
    annotations = tmp_path / 'annotations.json'
    annotations.write_text(json.dumps({'documents': {path.name: {'sha256': file_sha256(path),
        'regions': [{'page_no': 1, 'bbox': [30, 40, 200, 180], 'caption': 'Cover diagram',
                     'step_text': COVER}]}}}), encoding='utf8')
    reviewed = build_figure_catalog(data, index, annotations)
    assert len(reviewed['figures']) == 1 and reviewed['figures'][0]['reviewed']
    figures = FigureIndex(data, index)
    assert len(figures.associate(path.name, 1, COVER + ' [1]', 1)) == 1
    annotations.write_text(annotations.read_text().replace(file_sha256(path), '0' * 64))
    invalid = build_figure_catalog(data, index, annotations)
    assert not invalid['figures'] and invalid['errors']


def test_sse_figures_persist_and_figure_endpoint_is_scoped(diagrams, tmp_path):
    data, index_dir, path, _ = diagrams
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(data / 'Other.pdf')
    cfg = Config(data_dir=data, index_dir=index_dir, llm_backend='rule', min_score=.1)
    index = BM25Index()
    index.add(Chunk('instructions', '1. ' + COVER + '\n2. ' + WATER, path.name, 1, ''))
    for n, text in enumerate(['Battery maintenance and storage.', 'Warranty terms and transport.',
                              'Power supply specifications.', 'Cleaning filters and brushes.']):
        index.add(Chunk(f'background-{n}', text, 'Other.pdf', 1, ''))
    index.build()
    class CoverOnly(BaseLLM):
        def generate(self, *args):
            return COVER + ' [1]'
    agent = ProductDocAgent(Retriever(index, cfg), CoverOnly(), cfg)
    with TestClient(create_app(cfg, agent, tmp_path / 'session.sqlite3', warmup=False)) as client:
        manuals = client.get('/api/manuals').json()
        mid = next(m['id'] for m in manuals if m['name'] == path.name)
        other = next(m['id'] for m in manuals if m['name'] == 'Other.pdf')
        sid = client.post('/api/sessions').json()['id']
        response = client.post(f'/api/sessions/{sid}/chat', json={'question': COVER, 'source_id': mid})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        result = events[-1]['result']
        assert result['status'] == 'generated'
        figures = [f for s in result['sources'] for f in s['figures']]
        assert len(figures) == 1
        figure = figures[0]
        assert client.get(figure['url']).headers['content-type'] == 'image/png'
        assert client.get(f"/api/manuals/{other}/figures/{figure['id']}").status_code == 404
        assert client.get(f'/api/manuals/{mid}/figures/not-a-figure').status_code == 404
        saved = client.get(f'/api/sessions/{sid}').json()['messages'][-1]['result']
        assert saved['sources'][0]['figures'][0]['id'] == figure['id']


def test_inline_icon_belongs_to_its_own_instruction(tmp_path):
    data, index = tmp_path / 'manuals', tmp_path / 'index'
    data.mkdir()
    path = data / 'Watch.pdf'
    instruction = 'Select Heart Rate to start a single measurement.'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_text((30, 25), '1. Turn off continuous heart monitoring.', fontsize=10)
        page.insert_text((30, 60), '2. Select ', fontsize=10)
        page.draw_rect((76, 47, 96, 67), color=(1, 0, 0), fill=(1, 0, 0))
        page.insert_text((97, 60), 'Heart Rate to start a single measurement.', fontsize=10)
        pdf.save(path)
    build_figure_catalog(data, index)
    figures = FigureIndex(data, index)
    chosen = figures.associate(path.name, 1, instruction + ' [1]', 1)
    assert len(chosen) == 1
    assert chosen[0]['bbox'][0] <= 30 and chosen[0]['bbox'][2] > 200
    assert not figures.associate(path.name, 1, 'Turn off continuous heart monitoring. [1]', 1)


def test_paragraph_does_not_attach_export_diagram_to_recording_duration(tmp_path):
    data, index = tmp_path / 'manuals', tmp_path / 'index'
    data.mkdir()
    path = data / 'Recorder.pdf'
    export = 'Connect the recorder to a computer to export files.'
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_textbox((25, 20, 470, 65), 'Recording lasts fourteen hours. ' + export, fontsize=10)
        page.draw_rect((120, 80, 300, 150), color=(0, 0, 1))
        pdf.save(path)
    build_figure_catalog(data, index)
    figures = FigureIndex(data, index)
    assert not figures.associate(path.name, 1, 'Recording lasts fourteen hours. [1]', 1)
    assert len(figures.associate(path.name, 1, export + ' [1]', 1)) == 1


def test_partial_build_preserves_other_manuals(diagrams):
    data, index, path, catalog = diagrams
    old_ids = set(catalog.figures)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=500, height=400)
        page.insert_text((30, 35), 'Install the battery into the remote control.', fontsize=10)
        page.draw_rect((40, 55, 180, 125), color=(0, 1, 0))
        pdf.save(data / 'Other.pdf')
    payload = build_figure_catalog(data, index, sources=['Other.pdf'])
    assert set(payload['documents']) == {path.name, 'Other.pdf'}
    assert old_ids.issubset({f['id'] for f in payload['figures']})


def test_invalid_catalog_falls_back_to_original_page(diagrams):
    data, index, path, _ = diagrams
    catalog_path = index / 'figures' / 'catalog.json'
    payload = json.loads(catalog_path.read_text('utf8'))
    payload['figures'][0]['bbox'] = [0, 0, float('nan'), 100]
    catalog_path.write_text(json.dumps(payload), encoding='utf8')
    figures = FigureIndex(data, index)
    assert figures.error == 'catalog_invalid' and not figures.figures
    assert not figures.associate(path.name, 1, COVER + ' [1]', 1)
