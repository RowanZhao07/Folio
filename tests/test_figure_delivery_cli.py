"""Evaluation commands protect existing evidence before contacting a server."""
import argparse

import pytest

from scripts.evaluate_figure_delivery import main, safe_name


@pytest.mark.parametrize('value', ['../release', '..\\release', '/release', '', 'a*', 'a?' , 'a' * 65])
def test_unsafe_output_prefixes_are_rejected(value):
    with pytest.raises(argparse.ArgumentTypeError):
        safe_name(value)


def test_existing_prefix_is_refused_before_any_server_request(tmp_path, monkeypatch):
    existing = tmp_path / 'release-default-mic-windscreen.json'
    existing.write_text('original evidence', encoding='utf-8')
    monkeypatch.setattr('scripts.evaluate_figure_delivery.urllib.request.build_opener',
                        lambda *args: pytest.fail('Existing records must be checked before any network setup'))
    with pytest.raises(SystemExit) as exc:
        main(['--output-dir', str(tmp_path), '--prefix', 'release'])
    assert exc.value.code == 2
    assert existing.read_text('utf-8') == 'original evidence'
    assert list(tmp_path.iterdir()) == [existing]
