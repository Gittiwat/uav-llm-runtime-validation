import csv
import hashlib
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_order  # noqa: E402

MODELS = ['deepseek-chat', 'deepseek-v4-pro', 'claude-sonnet-4.6', 'gpt-4.1-mini',
          'mistral-small-3.2', 'llama-3.3-70b', 'gpt-oss-120b']


def rows():
    return run_order.make_run_order(MODELS)


def test_totals():
    r = rows()
    assert len(r) == 918
    per = Counter(x['block'] for x in r)
    for b in range(1, 11):
        assert per[b] == (96 if b <= 3 else 90)
    assert sum(1 for x in r if x['cond'] == 'B1r') == 18


def test_each_run_once():
    r = rows()
    keys = [(x['scene'], x['seed'], x['n'], x['cond'], x['model']) for x in r]
    assert len(set(keys)) == len(keys) == 918
    main = Counter((x['cond']) for x in r)
    assert main['B1'] == 60 and main['Proposed'] == 420 and main['B2'] == 420


def test_seeds_and_order_index():
    r = rows()
    for x in r:
        base = 300 if x['scene'] == 'factory_hitech' else 310
        assert x['seed'] == base + x['block']
    for b in range(1, 11):
        assert [x['order'] for x in r if x['block'] == b] == list(range(1, 1 + sum(1 for x in r if x['block'] == b)))


def test_b1_model_blank_and_precedes_llm():
    r = rows()
    for x in r:
        if x['cond'] in ('B1', 'B1r'):
            assert x['model'] == ''
        else:
            assert x['model'] in MODELS
    for x in r:
        if x['cond'] in ('Proposed', 'B2'):
            b1 = [y for y in r if y['cond'] == 'B1' and y['block'] == x['block']
                  and (y['scene'], y['n']) == (x['scene'], x['n'])]
            assert len(b1) == 1 and b1[0]['order'] < x['order']


def test_b1r_after_main_and_only_blocks_1_3():
    r = rows()
    for b in range(1, 11):
        blk = [x for x in r if x['block'] == b]
        if b <= 3:
            assert [x['cond'] for x in blk[-6:]] == ['B1r'] * 6
            assert 'B1r' not in [x['cond'] for x in blk[:-6]]
            assert len({(x['scene'], x['n']) for x in blk[-6:]}) == 6
        else:
            assert all(x['cond'] != 'B1r' for x in blk)


def test_rotation_and_abba():
    r = rows()
    for b in range(1, 11):
        blk = [x for x in r if x['block'] == b and x['cond'] != 'B1r']
        k = (b - 1) % 7
        expect = MODELS[k:] + MODELS[:k]
        for i in range(0, 90, 15):
            cell = blk[i:i + 15]
            assert cell[0]['cond'] == 'B1'
            assert len({(c['scene'], c['n']) for c in cell}) == 1
            assert [c['model'] for c in cell[1::2]] == expect
            first, second = ('Proposed', 'B2') if b % 2 else ('B2', 'Proposed')
            assert [c['cond'] for c in cell[1::2]] == [first] * 7
            assert [c['cond'] for c in cell[2::2]] == [second] * 7


def test_shuffle_uses_block_rng():
    import random
    r = rows()
    for b in (1, 4, 10):
        rng = random.Random(20261128 + b)
        scenes = ['factory_hitech', 'farm_nonmuang']
        rng.shuffle(scenes)
        levels = [5, 10, 15]
        rng.shuffle(levels)
        blk = [x for x in r if x['block'] == b and x['cond'] == 'B1']
        assert [(x['scene'], x['n']) for x in blk] == [(s, n) for s in scenes for n in levels]


def test_deterministic_and_write(tmp_path):
    assert rows() == rows()
    p1, p2 = tmp_path / 'a.csv', tmp_path / 'b.csv'
    h1, h2 = run_order.write_run_order(str(p1)), run_order.write_run_order(str(p2))
    assert h1 == h2 == hashlib.sha256(p1.read_bytes()).hexdigest()
    with open(p1, newline='') as f:
        rd = list(csv.DictReader(f))
    assert list(rd[0].keys()) == ['block', 'order', 'scene', 'seed', 'n', 'cond', 'model']
    assert len(rd) == 918
    assert rd[0]['cond'] == 'B1' and rd[0]['model'] == ''


# ---------------------------------------------------------------- final pre-smoke review M-8: CLI
import pytest  # noqa: E402

RO = run_order
def test_cli_default_models_writes_the_file_and_prints_its_sha256(tmp_path, capsys):
    import hashlib
    out = tmp_path / 'run_order.csv'
    assert RO.main(['--out', str(out)]) == 0
    text = capsys.readouterr().out
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert f'sha256 {sha}' in text and '918 rows' in text
    ref = tmp_path / 'ref.csv'
    assert RO.write_run_order(str(ref)) == sha                      # same as the library function


def test_cli_six_models_keeps_the_default_order(tmp_path, capsys):
    out = tmp_path / 'run_order.csv'
    six = [m for m in RO.DEFAULT_MODELS if m != 'mistral-small-3.2']
    assert RO.main(['--models', *reversed(six), '--out', str(out)]) == 0
    ref = tmp_path / 'ref.csv'
    assert out.read_bytes() == (RO.write_run_order(str(ref), six) and ref.read_bytes())
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 * 2 * 3 * (1 + 2 * 6) + 18
    assert 'mistral-small-3.2' not in {r['model'] for r in rows}
    assert 'model order' in capsys.readouterr().out


@pytest.mark.parametrize('bad', [['--models', 'no-such-model'], ['--models', 'gpt-4.1-mini', 'gpt-4.1-mini'], []])
def test_cli_rejects_unknown_or_duplicate_models_and_needs_out(tmp_path, bad):
    args = bad + (['--out', str(tmp_path / 'x.csv')] if bad else [])
    if not bad:
        with pytest.raises(SystemExit) as e:
            RO.main(args)
        assert e.value.code == 2
        return
    assert RO.main(args) == 2
    assert not (tmp_path / 'x.csv').exists()


def test_cli_rng_seed_option(tmp_path):
    a, b = tmp_path / 'a.csv', tmp_path / 'b.csv'
    assert RO.main(['--out', str(a), '--rng-seed', '7']) == 0
    assert RO.write_run_order(str(b), None, 7) and a.read_bytes() == b.read_bytes()
