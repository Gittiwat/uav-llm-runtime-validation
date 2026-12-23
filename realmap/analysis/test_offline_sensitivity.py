import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import offline_sensitivity as O  # noqa: E402
from fixtures_stage6 import EventLog  # noqa: E402

LAT0, LON0 = 14.0, 100.0
M_LAT = 110574.0
M_LON = 111320.0 * math.cos(math.radians(LAT0))


def _ll(x, y):
    return LON0 + x / M_LON, LAT0 + y / M_LAT


def _building(eid, x0, y0, w, tags):
    pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + w), (x0, y0 + w), (x0, y0)]
    nodes, ids = [], []
    for k, (x, y) in enumerate(pts[:-1]):
        lon, lat = _ll(x, y)
        nodes.append({'type': 'node', 'id': eid * 10 + k, 'lat': lat, 'lon': lon})
        ids.append(eid * 10 + k)
    return nodes + [{'type': 'way', 'id': eid, 'nodes': ids + [ids[0]], 'tags': tags}]


@pytest.fixture
def hitech_fixture(tmp_path):
    el = []
    el += _building(1, -50, -50, 20, {'building': 'industrial', 'height': '15 m'})
    el += _building(2, 0, 0, 20, {'building': 'yes', 'building:levels': '4'})
    el += _building(3, 40, 40, 20, {'building': 'yes'})
    el += _building(4, 150, 0, 20, {'building': 'yes', 'height': '9'})     # outside the window
    el += _building(5, -80, 40, 10, {'building': 'warehouse'})              # typed default
    p = tmp_path / 'raw.json'
    p.write_text(json.dumps({'elements': el}))
    cfg = {'name': 't', 'center_lat': LAT0, 'center_lon': LON0, 'size_x': 200.0, 'size_y': 200.0,
           'z_max': 14.0, 'building_height_default': 10.0, 'building_height_by_type': {'warehouse': 10.0},
           'level_height': 3.5}
    return str(p), cfg


def test_height_counts_three_building_fixture(hitech_fixture):
    osm, cfg = hitech_fixture
    r = O.count_building_heights(osm, cfg)
    assert r['n_buildings'] == 4                      # building 4 lies outside the window
    assert r['height_tag'] == 1
    assert r['levels_tag'] == 1
    assert r['defaulted'] == 2
    assert r['defaulted_at_default_height'] == 1      # the 'yes' building; the warehouse has its own type height
    assert r['level_height'] == 3.5


SLACK_M = 0.5


def _orchard(spacing, crown=0.5, x_rng=(-10, 10), y_rng=(-15, 15)):
    """Trees at multiples of the spacing, so a denser orchard (12, 6, 3 m) contains the sparser one."""
    out = []
    kx = int(math.ceil(x_rng[0] / spacing))
    while kx * spacing <= x_rng[1]:
        ky = int(math.ceil(y_rng[0] / spacing))
        while ky * spacing <= y_rng[1]:
            out.append({'type': 'tree', 'x': kx * spacing, 'y': ky * spacing, 'crown_r': crown})
            ky += 1
        kx += 1
    return out


def test_tree_spacing_denser_orchard_never_shorter():
    pairs = [((-18.0, 0.5), (18.0, 0.5)), ((-18.0, 7.0), (18.0, -6.0)), ((-18.0, -12.0), (18.0, 12.0))]
    res = {}
    for s in (12.0, 6.0, 3.0):
        res[s] = O.pair_metrics(_orchard(s), 40.0, 40.0, pairs, res=1.0, margin=1.0, workers=1)
    for a, b, c in zip(res[12.0], res[6.0], res[3.0]):
        assert a['found'] and b['found'] and c['found']
        # grid A* with line-of-sight pruning is not exactly optimal, so a denser orchard can shorten a
        # path by a fraction of a metre (seen: 0.26 m); monotone within that tolerance
        assert a['path_m'] <= b['path_m'] + SLACK_M
        assert b['path_m'] <= c['path_m'] + SLACK_M
    assert res[3.0][2]['path_m'] > res[12.0][2]['path_m'] + 3.0    # the dense orchard forces a detour
    summ = O.compare_spacings(res, baseline=6.0)
    assert summ[3.0]['n_path_changed'] >= 1
    assert summ[6.0]['n_path_changed'] == 0
    assert summ[6.0]['n_pairs'] == 3


def test_summary_percentiles_use_pairs_with_straight_at_least_3m():
    rows = [{'straight_m': 100.0, 'path_m': 110.0, 'found': True},
            {'straight_m': 100.0, 'path_m': 120.0, 'found': True},
            {'straight_m': 1.0, 'path_m': 50.0, 'found': True},          # hover, left out
            {'straight_m': 100.0, 'path_m': float('nan'), 'found': False}]
    s = O.compare_spacings({6.0: rows}, baseline=6.0)[6.0]
    assert s['n_pairs'] == 4 and s['n_unreachable'] == 1 and s['n_ratio'] == 2
    assert s['ratio_median'] == pytest.approx(1.15)


def test_cap_scale_overcap_synthetic(tmp_path):
    ev = EventLog(cond='B1')
    ev.start()
    ev.decision(2.0, [(0, 0.0, 0.0, 666.7), (1, 0.0, 0.0, 666.7)], [(0, 100.0, 0.0)])   # before inject: ignored
    ev.inject(5.0, [(0, 100.0)])
    # drone 0 capped at 100 m, drone 1 uncapped (not counted); targets 90, 110, 130 m away
    ev.decision(6.0, [(0, 0.0, 0.0, 100.0), (1, 0.0, 0.0, 666.7)], [(1, 90.0, 0.0), (2, 0.0, 110.0), (3, 130.0, 0.0)])
    path = ev.write(str(tmp_path / 'events.csv'))
    r = O.cap_scale_overcap([path], plan_max_range=666.7)
    assert r[1.0]['pairs'] == 3 and r[1.0]['over'] == 2
    assert r[0.75]['over'] == 3                      # cap 75: all three exceed it
    assert r[1.25]['over'] == 1                      # cap 125: only the 130 m target
    assert r[1.0]['share'] == pytest.approx(2 / 3)


def test_cap_scale_no_event_or_empty(tmp_path):
    ev = EventLog()
    ev.start()
    p = ev.write(str(tmp_path / 'events.csv'))
    r = O.cap_scale_overcap([p, str(tmp_path / 'missing.csv')], plan_max_range=666.7)
    assert r[1.0]['pairs'] == 0 and math.isnan(r[1.0]['share'])


# ----------------------------------------------------------------- spacing x executed assignments
EXP = os.path.abspath(os.path.join(HERE, '..', 'experiment'))
sys.path.insert(0, EXP)
import campaign_lib as C  # noqa: E402
import run_order as RO  # noqa: E402

A = (-18.0, -12.0, 18.0, 12.0, 45.0)        # straight 43.27, path 43.38 at 12 m, 49.46 at 3 m; cap 45 m
HOVER = (0.0, 0.0, 1.0, 0.0, 45.0)          # straight < 3 m, skipped


def _events(d, run_id, cond, assigns, terminal='COMPLETE'):
    os.makedirs(d, exist_ok=True)
    ev = EventLog(run_id=run_id, cond='B1' if cond == 'B1r' else cond)
    ev.start()
    for i, (ax, ay, tx, ty, cap) in enumerate(assigns):
        ev.assign(3.0 + i, 0, i, tx, ty, ax=ax, ay=ay, cap=cap)
    if terminal:
        ev.terminal(terminal, 50.0)
    ev.write(os.path.join(d, 'events.csv'))


def _campaign(base, specs):
    """Driver layout: run_order.csv, attempts.csv and runs/<run_id>/attempt_<k>/events.csv.
    specs: (block, scene, seed, cond, model, [(reason, final, assigns, terminal), ...])."""
    os.makedirs(base, exist_ok=True)
    rows = [{'block': b, 'order': i, 'scene': sc, 'seed': sd, 'n': 5, 'cond': c, 'model': m}
            for i, (b, sc, sd, c, m, _a) in enumerate(specs)]
    with open(os.path.join(base, 'run_order.csv'), 'w', newline='') as f:
        import csv
        w = csv.DictWriter(f, fieldnames=RO.FIELDS, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row, (_b, _sc, _sd, cond, _m, atts) in zip(rows, specs):
        rid = C.run_id_for(row)
        for k, (reason, final, assigns, terminal) in enumerate(atts, start=1):
            rd = C.attempt_dir(base, rid, k)
            _events(rd, rid, cond, assigns, terminal)
            C.append_attempt(os.path.join(base, 'attempts.csv'), {
                'run_id': rid, 'block': row['block'], 'attempt': k, 'reason': reason,
                'retry': int(C.RETRY[reason]), 'final': int(final), 'cost': 0.0, 'wall_s': 1.0,
                'terminal': terminal or '', 'rundir': os.path.relpath(rd, base),
                'started_at': '2026-12-01T00:00:00'})
    return rows


def _stage6_campaign(base):
    F, H = 'farm_nonmuang', 'factory_hitech'
    _campaign(base, [
        (1, F, 311, 'B1', '', [('ok', True, [A], 'COMPLETE')]),
        # first attempt planner_died (no result), retry ok: the primary analysis uses the first attempt
        (1, F, 311, 'Proposed', 'm', [('planner_died', False, [A], None), ('ok', True, [A, HOVER], 'COMPLETE')]),
        (1, F, 311, 'B2', 'm', [('ok', True, [A, HOVER], 'COMPLETE')]),
        (1, H, 301, 'B1', '', [('ok', True, [A], 'COMPLETE')]),                 # other scene
        # block 2 is incomplete (B2 has no final attempt): left out
        (2, F, 312, 'B1', '', [('ok', True, [A], 'COMPLETE')]),
        (2, F, 312, 'B2', 'm', [('abort', False, [A], 'ABORT')]),
    ])
    # a folder cut by a crash and kept by the driver: never read
    _events(os.path.join(base, 'runs', 'B1_RM6_farm_nonmuang_T5_s311', 'attempt_1_stale20261201'),
            'B1_RM6_farm_nonmuang_T5_s311', 'B1', [A, A, A])


def test_spacing_path_metrics_on_driver_layout(tmp_path):
    base = str(tmp_path / 'campaign')
    _stage6_campaign(base)
    objs = {s: _orchard(s) for s in (12.0, 6.0, 3.0)}
    r = O.spacing_path_metrics(base, spacings=(12.0, 6.0, 3.0), objects_by_spacing=objs,
                               size=(40.0, 40.0), margin=1.0, workers=1)
    assert r['n_runs'] == 2 and r['n_skipped'] == 0            # B1 and B2 of block 1, farm scene
    s = {(x['spacing'], x['cond']): x for x in r['summary']}
    assert set(c for _sp, c in s) == {'B1', 'B2'}               # Proposed first attempt unusable
    assert s[(12.0, 'B2')]['executed_path_violations'] == 0
    assert s[(3.0, 'B2')]['executed_path_violations'] == 1
    assert s[(3.0, 'B2')]['hidden_over_cap'] == 1
    assert s[(3.0, 'B2')]['n_assign'] == 1                      # hover left out
    assert s[(3.0, 'B2')]['runs_with_violation'] == 1
    assert s[(3.0, 'B1')]['n_assign'] == 1                      # not the 3 commands of the stale folder
    assert s[(3.0, 'B1')]['executed_path_violations'] == 1
    assert len(r['per_run']) == 2 * 3


def test_find_b1_events_on_driver_layout(tmp_path):
    base = str(tmp_path / 'campaign')
    _stage6_campaign(base)
    evs = O.find_b1_events(base)
    assert [os.path.relpath(e, base) for e in evs] == [
        os.path.join('runs', 'B1_RM6_farm_nonmuang_T5_s311', 'attempt_1', 'events.csv'),
        os.path.join('runs', 'B1_RM6_factory_hitech_T5_s301', 'attempt_1', 'events.csv')]
