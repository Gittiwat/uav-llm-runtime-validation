import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import freeze  # noqa: E402

TODAY = datetime.date(2026, 12, 1)
STOP = '2026-12-31'


def setup_files(tmp_path):
    a = tmp_path / 'a.txt'
    b = tmp_path / 'b.csv'
    a.write_text('alpha')
    b.write_text('1,2,3\n')
    return {'design_doc': str(a), 'run_order_csv': str(b)}


def test_identical_files_ok(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {'prompt_hash': '83c771cd691b'})
    assert freeze.verify_freeze(m, lambda k: paths[k], today=TODAY) == []


def test_manifest_content(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {'r_version': '4.3.3'})
    assert m['stop_date'] == STOP
    assert m['extra'] == {'r_version': '4.3.3'}
    assert m['files']['design_doc']['path'] == freeze.public_path(paths['design_doc'])
    assert len(m['files']['design_doc']['sha256']) == 64
    datetime.datetime.fromisoformat(m['created_at'])


def test_modified_file_detected(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {})
    (tmp_path / 'a.txt').write_text('alpha2')
    assert freeze.verify_freeze(m, lambda k: paths[k], today=TODAY) == [
        'design_doc: sha256 mismatch']


def test_missing_file_detected(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {})
    os.remove(paths['run_order_csv'])
    assert freeze.verify_freeze(m, lambda k: paths[k], today=TODAY) == [
        'run_order_csv: missing file']


def test_stop_date_passed(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {})
    late = datetime.date(2027, 1, 1)
    assert freeze.verify_freeze(m, lambda k: paths[k], today=late) == [
        'stop_date passed (2026-12-31)']
    on_day = datetime.date(2026, 12, 31)
    assert freeze.verify_freeze(m, lambda k: paths[k], today=on_day) == []


def test_resolve_maps_other_location(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {})
    other = tmp_path / 'vm'
    other.mkdir()
    moved = {k: str(other / os.path.basename(p)) for k, p in paths.items()}
    for k, p in paths.items():
        (other / os.path.basename(p)).write_bytes(open(p, 'rb').read())
    assert freeze.verify_freeze(m, lambda k: moved[k], today=TODAY) == []


def test_write_load_roundtrip(tmp_path):
    paths = setup_files(tmp_path)
    m = freeze.make_freeze(paths, STOP, {'r_packages': {'lme4': '1.1'}})
    out = tmp_path / 'freeze.json'
    freeze.write_freeze(str(out), m)
    assert freeze.load_freeze(str(out)) == m
    text = out.read_text()
    assert json.loads(text) == m
    assert text.startswith('{\n  "created_at"')


def test_freeze_keys_plain_strings():
    assert isinstance(freeze.FREEZE_KEYS, list)
    assert all(isinstance(k, str) for k in freeze.FREEZE_KEYS)


def _no_personal_path(text):
    from pathlib import Path
    assert str(Path.home()) not in text
    assert '/home/' not in text and 'C:\\Users' not in text and 'C:\\\\Users' not in text


def test_manifest_paths_hide_the_home_directory(tmp_path, monkeypatch):
    # final review Minor 1: the manifest goes to OSF, so its 'path' strings must not carry the
    # home directory; the check itself still reads the real files through the freeze map
    home = tmp_path / 'hm'
    (home / 'drone_ws').mkdir(parents=True)
    monkeypatch.setenv('HOME', str(home))
    a = home / 'drone_ws' / 'stage5.yaml'
    a.write_text('x: 1\n')
    repo_file = os.path.join(freeze.REPO_ROOT, 'realmap', 'experiment', 'freeze.py')
    paths = {'stage5_yaml': str(a), 'driver_and_libs': repo_file}
    m = freeze.make_freeze(paths, STOP, {})
    out = tmp_path / 'freeze.json'
    freeze.write_freeze(str(out), m)
    _no_personal_path(out.read_text())
    assert m['files']['stage5_yaml']['path'] == '~/drone_ws/stage5.yaml'
    assert m['files']['driver_and_libs']['path'] == 'realmap/experiment/freeze.py'
    assert freeze.verify_freeze(m, lambda k: paths[k], today=TODAY) == []


def test_public_path():
    from pathlib import Path
    home = str(Path.home())
    assert freeze.public_path(os.path.join(home, 'a', 'b.csv')) == '~/a/b.csv'
    assert freeze.public_path(os.path.join(home, 'a', 'b.csv'), os.path.join(home, 'a')) == 'b.csv'
    assert freeze.public_path(os.path.join(freeze.REPO_ROOT, 'x', 'y')) == 'x/y'
    assert freeze.public_path('/opt/ros/humble/setup.bash') == '/opt/ros/humble/setup.bash'
