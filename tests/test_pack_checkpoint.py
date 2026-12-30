"""Tests of the checkpoint package."""
import json
import zipfile

import pytest

import pack_checkpoint as pc


@pytest.fixture
def files(tmp_path):
    report = tmp_path / 'report.md'
    report.write_text('# Result\n\nEverything ran.\n', encoding='utf-8')
    data = tmp_path / 'a.json'
    data.write_text('{}')
    return report, data


def test_package_records_and_verifies(files, tmp_path):
    report, data = files
    source = pc.ROOT / 'requirements.txt'
    path = pc.pack('t', report, [data, source], folder=tmp_path, allow_dirty=True)
    assert pc.verify(path) == []
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('MANIFEST.json'))
    assert set(manifest['files']) == {'REPORT.md', 'a.json', 'requirements.txt'}
    assert len(manifest['provenance']['repository']['commit']) == 40
    assert manifest['provenance']['packages']['numpy']


def test_same_content_gives_same_bytes(files, tmp_path):
    report, data = files
    first = pc.pack('t', report, [data], folder=tmp_path, allow_dirty=True).read_bytes()
    second = pc.pack('t', report, [data], folder=tmp_path, allow_dirty=True).read_bytes()
    assert first == second


def test_changed_file_is_found(files, tmp_path):
    report, data = files
    path = pc.pack('t', report, [data], folder=tmp_path, allow_dirty=True)
    with zipfile.ZipFile(path) as archive:
        content = {n: archive.read(n) for n in archive.namelist()}
    content['a.json'] = b'{"x": 1}'
    with zipfile.ZipFile(path, 'w') as archive:
        for name, value in content.items():
            archive.writestr(name, value)
    assert pc.verify(path) == ['changed: a.json']


def test_refusals(files, tmp_path):
    report, data = files
    with pytest.raises(ValueError, match='not found'):
        pc.pack('t', report, [tmp_path / 'none'], folder=tmp_path, allow_dirty=True)
    with pytest.raises(ValueError, match='two files'):
        pc.pack('t', report, [data, data], folder=tmp_path, allow_dirty=True)
    report.write_text('TODO')
    with pytest.raises(ValueError, match='TODO'):
        pc.pack('t', report, [data], folder=tmp_path, allow_dirty=True)
