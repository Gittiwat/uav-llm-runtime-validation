#!/usr/bin/env python3
"""Offline sensitivity analyses of values the authors chose themselves (design doc section 5).
Runs on the analysis machine, no ROS. Descriptive only.

  1. Building heights   how many extruded buildings of the factory scene carry an OSM height tag,
                        a building:levels tag, or fall back to an assumed height.
  2. Tree spacing       the farm scene is rebuilt with orchard_spacing 5 and 8 m (the scene
                        generator, unchanged, run as a subprocess in a temp dir) and the relay's
                        path/straight ratio and path_m are recomputed for every start->target and
                        target->target pair of the 20 farm plans, compared with the 6 m scene.
  3. Cap scale          share of (capped idle drone, target) pairs in B1 DECISION snapshots after
                        EVENT_INJECT whose straight distance exceeds factor x cap.

Usage
  python3 offline_sensitivity.py --out <dir> [--runs <campaign dir> [--run-order <csv>]] [--workers N]
--runs is the driver's --out folder; 2b and 3 use the runs stage6_analysis uses (complete blocks,
first attempt with a usable reason).
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REALMAP = os.path.abspath(os.path.join(HERE, '..'))
for _p in (HERE, REALMAP, os.path.join(REALMAP, 'experiment'), os.path.join(REALMAP, 'real_map', 'real_map')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import join_lib as J  # noqa: E402
from global_path import build_grid, path_length, plan_path  # noqa: E402

MIN_STRAIGHT_M = J.MIN_STRAIGHT_M
RELAY_RES, RELAY_MARGIN = 1.0, 3.0
CHANGE_TOL_M = 1e-6
_GRID = None


# ----------------------------------------------------------------- 1. building heights
def count_building_heights(osm_path, cfg) -> dict:
    """Count the buildings osm2scene extrudes (same projection, window and tag rules)."""
    import osm2scene as S
    from pyproj import Transformer
    from shapely.geometry import box
    tm = Transformer.from_crs('EPSG:4326', f"+proj=tmerc +lat_0={cfg['center_lat']} +lon_0={cfg['center_lon']} "
                              "+k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", always_xy=True)
    sx, sy = cfg['size_x'], cfg['size_y']
    win = box(-sx / 2, -sy / 2, sx / 2, sy / 2)
    feats = S.load_features(osm_path, lambda lon, lat: tm.transform(lon, lat))
    hdef, htype, lvl = cfg['building_height_default'], cfg.get('building_height_by_type', {}), cfg['level_height']
    out = {'n_buildings': 0, 'height_tag': 0, 'levels_tag': 0, 'defaulted': 0,
           'defaulted_at_default_height': 0, 'default_height': hdef, 'level_height': lvl,
           'defaulted_by_type': {}}
    for t, g in feats:
        if 'building' not in t:
            continue
        for _p in S.polys_of(g.intersection(win)):
            out['n_buildings'] += 1
            kind = 'default'
            if 'height' in t:                      # osm2scene: an unparseable height keeps the default
                try:
                    float(str(t['height']).split()[0]); kind = 'height'
                except ValueError:
                    pass
            elif 'building:levels' in t:
                try:
                    float(t['building:levels']); kind = 'levels'
                except ValueError:
                    pass
            if kind == 'height':
                out['height_tag'] += 1
            elif kind == 'levels':
                out['levels_tag'] += 1
            else:
                out['defaulted'] += 1
                b = t['building']
                out['defaulted_by_type'][b] = out['defaulted_by_type'].get(b, 0) + 1
                if b not in htype:
                    out['defaulted_at_default_height'] += 1
    return out


# ----------------------------------------------------------------- 2. relay pair metrics
def _one(pair):
    a, b = pair
    wp = plan_path(_GRID, a, b)
    straight = math.hypot(b[0] - a[0], b[1] - a[1])
    if wp is None:
        return {'straight_m': straight, 'path_m': float('nan'), 'n_wp': 0, 'found': False}
    return {'straight_m': straight, 'path_m': path_length(a, wp), 'n_wp': len(wp), 'found': True}


def pair_metrics(objects, size_x, size_y, pairs, res=RELAY_RES, margin=RELAY_MARGIN, workers=None) -> list:
    """Relay A* path length and straight distance for each ((x, y), (x, y)) pair on one scene grid."""
    global _GRID
    _GRID = build_grid(objects, size_x, size_y, res=res, margin=margin)
    pairs = [((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))) for a, b in pairs]
    if workers is None:
        workers = min(os.cpu_count() or 1, 8) if len(pairs) > 30 else 1
    try:
        if workers > 1:
            with mp.get_context('fork').Pool(workers) as pool:
                return pool.map(_one, pairs, chunksize=8)
        return [_one(p) for p in pairs]
    finally:
        _GRID = None


def farm_pairs(scene: dict, seeds, n=15) -> list:
    """Unique unordered start->target and target->target pairs over the T<n> plan of each seed."""
    import exp_plan as E
    seen, out = set(), []
    starts = [(float(s['x']), float(s['y'])) for s in scene['starts']]
    for seed in seeds:
        tg = [(t['x'], t['y']) for t in E.targets_nested(scene, seed, n)]
        cand = [(s, t) for s in starts for t in tg] + [(tg[i], tg[j]) for i in range(len(tg)) for j in range(i + 1, len(tg))]
        for a, b in cand:
            key = (a, b) if a <= b else (b, a)
            if key not in seen:
                seen.add(key); out.append((a, b))
    return out


def compare_spacings(metrics_by_spacing: dict, baseline: float) -> dict:
    """Per spacing: ratio (path/straight, pairs with straight >= 3 m and a path) median and 2.5/97.5
    percentiles, median path_m, and the number of pairs whose path_m differs from the baseline."""
    base = metrics_by_spacing[baseline]
    out = {}
    for s, rows in metrics_by_spacing.items():
        ratios = [r['path_m'] / r['straight_m'] for r in rows
                  if r['found'] and r['straight_m'] >= MIN_STRAIGHT_M]
        paths = [r['path_m'] for r in rows if r['found']]
        changed = 0
        for r, b in zip(rows, base):
            if r['found'] != b['found'] or (r['found'] and abs(r['path_m'] - b['path_m']) > CHANGE_TOL_M):
                changed += 1
        q = (lambda p: float(np.percentile(ratios, p))) if ratios else (lambda p: float('nan'))
        out[s] = {'n_pairs': len(rows), 'n_unreachable': sum(1 for r in rows if not r['found']),
                  'n_ratio': len(ratios), 'ratio_median': q(50), 'ratio_p2_5': q(2.5), 'ratio_p97_5': q(97.5),
                  'path_median_m': float(np.median(paths)) if paths else float('nan'),
                  'n_path_changed': changed}
    return out


def regenerate_farm_objects(spacing, tmp_root, cfg_path=None, osm_path=None) -> dict:
    """Run osm2scene on a modified copy of the farm yaml (original untouched); return objects.json."""
    cfg_path = cfg_path or os.path.join(REALMAP, 'scene_farm_nonmuang.yaml')
    osm_path = osm_path or os.path.join(REALMAP, 'raw', 'nonmuang.json')
    cfg = yaml.safe_load(open(cfg_path))
    cfg['orchard_spacing'] = float(spacing)
    d = os.path.join(tmp_root, f'sp{spacing}')
    os.makedirs(d, exist_ok=True)
    cp = os.path.join(d, 'scene.yaml')
    yaml.safe_dump(cfg, open(cp, 'w'), sort_keys=False)
    subprocess.run([sys.executable, os.path.join(REALMAP, 'osm2scene.py'), cp, '--osm', osm_path,
                    '--out', os.path.join(d, 'out')], check=True, stdout=subprocess.DEVNULL)
    return json.load(open(os.path.join(d, 'out', cfg['name'], 'objects.json')))


def tree_spacing_sweep(scene: dict, objects_by_spacing: dict, pairs, baseline=6.0, workers=None):
    mets = {s: pair_metrics(o['objects'] if isinstance(o, dict) else o, scene['map_size_x'],
                            scene['map_size_y'], pairs, workers=workers)
            for s, o in objects_by_spacing.items()}
    return mets, compare_spacings(mets, baseline)


# ----------------------------------------------------------------- 2b. spacing x executed assignments
def campaign_runs(runs_dir, run_order=None) -> list:
    """Run attempts the pre-registered analysis uses, picked the same way as stage6_analysis:
    run_order.csv (default <runs_dir>/run_order.csv) plus attempts.csv, complete blocks only,
    each run's first attempt, kept only when its reason is usable (ok, abort, all_calls_failed)
    and its events.csv exists. Retried, stale, auth-cut and metrics-error folders are never
    read. Returns [{'run_id', 'cond', 'scene', 'rundir'}] in run order."""
    import campaign_lib as C
    import stage6_analysis as A
    rows = C.read_run_order(run_order or os.path.join(runs_dir, 'run_order.csv'))
    hist = A.attempts_by_run(os.path.join(runs_dir, 'attempts.csv'))
    done = set(A.complete_blocks(rows, hist)[0])
    out = []
    for r in rows:
        if r['block'] not in done:
            continue
        rid = C.run_id_for(r)
        att = A.pick(hist.get(rid, []), 'first')
        if att is None or att['reason'] not in A.USABLE:
            continue
        d = os.path.join(runs_dir, att['rundir'])
        if os.path.isfile(os.path.join(d, 'events.csv')):
            out.append({'run_id': rid, 'cond': r['cond'], 'scene': r['scene'], 'rundir': d})
    return out


def _farm_run_dirs(runs_dir, scene_name='farm_nonmuang', run_order=None):
    return [(x['cond'], x['rundir'], x['run_id']) for x in campaign_runs(runs_dir, run_order)
            if x['scene'] == scene_name]


def spacing_path_metrics(runs_dir, spacings=(5.0, 6.0, 8.0), objects_by_spacing=None, size=None,
                         scene_name='farm_nonmuang', res=RELAY_RES, margin=RELAY_MARGIN, workers=None,
                         run_order=None) -> dict:
    """Recompute path_m of every executed ASSIGN of the farm runs (campaign_runs: driver layout,
    complete blocks, first usable attempt) on each orchard spacing's relay grid
    (start = assign_x/assign_y, goal = target_x/target_y; hover commands with straight < 3 m left out)
    and count executed_path_violations (path_m > cap) and hidden_over_cap (dist <= cap < path_m).
    Runs without a COMPLETE/ABORT row are skipped. objects_by_spacing {spacing: objects list or
    objects.json dict} and size (size_x, size_y) default to regenerated farm scenes (6 m = shipped)."""
    tmp = None
    if objects_by_spacing is None:
        tmp = tempfile.TemporaryDirectory()
        objects_by_spacing = {s: (json.load(open(os.path.join(REALMAP, 'scenes', scene_name, 'objects.json')))
                                  if s == 6.0 else regenerate_farm_objects(s, tmp.name)) for s in spacings}
    if size is None:
        sc = yaml.safe_load(open(os.path.join(REALMAP, 'scenes', scene_name, 'scene.yaml')))
        size = (sc['map_size_x'], sc['map_size_y'])
    runs, n_skipped = [], 0
    for cond, d, run_id in _farm_run_dirs(runs_dir, scene_name, run_order):
        rows = J.read_events(os.path.join(d, 'events.csv'))
        if not rows or J.terminal_event(rows) is None:
            n_skipped += 1
            continue
        items = []
        for r in rows:
            if r.get('event_type') != 'ASSIGN':
                continue
            ex = J.extra(r)
            vals = [J._f(r.get(k)) for k in ('assign_x', 'assign_y', 'target_x', 'target_y')]
            cap, dist = J._f(ex.get('cap')), J._f(ex.get('dist'))
            if None in vals or cap is None or dist is None:
                continue
            if math.hypot(vals[2] - vals[0], vals[3] - vals[1]) < MIN_STRAIGHT_M:
                continue
            items.append(((vals[0], vals[1]), (vals[2], vals[3]), cap, dist))
        runs.append((cond, run_id, items))
    uniq = sorted({(a, b) for _c, _n, it in runs for a, b, _cap, _d in it})
    per_run, summary = [], {}
    for sp in spacings:
        o = objects_by_spacing[sp]
        m = pair_metrics(o['objects'] if isinstance(o, dict) else o, size[0], size[1], uniq,
                         res=res, margin=margin, workers=workers) if uniq else []
        pm = dict(zip(uniq, (x['path_m'] for x in m)))
        for cond, name, items in runs:
            viol = hidden = 0
            for a, b, cap, dist in items:
                p = pm[(a, b)]
                if p > cap + J.EPS:                   # NaN (no path) is never counted as a violation
                    viol += 1
                    hidden += int(dist <= cap + J.EPS)
            per_run.append({'spacing': sp, 'cond': cond, 'run': name, 'n_assign': len(items),
                            'executed_path_violations': viol, 'hidden_over_cap': hidden})
        for cond in sorted({c for c, _n, _i in runs}):
            sel = [x for x in per_run if x['spacing'] == sp and x['cond'] == cond]
            summary[(sp, cond)] = {'spacing': sp, 'cond': cond, 'n_runs': len(sel),
                                   'n_assign': sum(x['n_assign'] for x in sel),
                                   'executed_path_violations': sum(x['executed_path_violations'] for x in sel),
                                   'hidden_over_cap': sum(x['hidden_over_cap'] for x in sel),
                                   'runs_with_violation': sum(x['executed_path_violations'] > 0 for x in sel),
                                   'runs_with_hidden': sum(x['hidden_over_cap'] > 0 for x in sel)}
    if tmp:
        tmp.cleanup()
    return {'per_run': per_run, 'summary': list(summary.values()), 'n_runs': len(runs), 'n_skipped': n_skipped}


# ----------------------------------------------------------------- 3. cap scale
def cap_scale_overcap(events_csvs, factors=(0.75, 1.0, 1.25), plan_max_range=None) -> dict:
    """From B1 DECISION snapshots after EVENT_INJECT: share of (capped idle drone, target) pairs whose
    straight distance exceeds factor x cap. Capped = snapshot max_range below the plan's max_range
    (plan.json next to events.csv unless plan_max_range is given). Runs without a usable log or
    without an event contribute nothing."""
    tot = {f: {'over': 0, 'pairs': 0, 'runs': 0} for f in factors}
    for ev in events_csvs:
        rows = J.read_events(ev)
        if not rows:
            continue
        i0, _ = J._inject(rows)
        if i0 is None:
            continue
        gmax = J._plan_max_range(ev, plan_max_range)
        used = False
        for r in rows[i0 + 1:]:
            if r.get('event_type') != 'DECISION':
                continue
            snap = J.extra(r).get('snapshot') or {}
            for d in snap.get('drones') or []:
                cap = J._f(d.get('max_range'))
                if cap is None or not cap < gmax - J.EPS:
                    continue
                for t in snap.get('targets') or []:
                    dist = math.hypot(float(d['x']) - float(t['x']), float(d['y']) - float(t['y']))
                    used = True
                    for f in factors:
                        tot[f]['pairs'] += 1
                        tot[f]['over'] += int(dist > f * cap + J.EPS)
        for f in factors:
            tot[f]['runs'] += int(used)
    return {f: {**v, 'share': (v['over'] / v['pairs']) if v['pairs'] else float('nan')} for f, v in tot.items()}


# ----------------------------------------------------------------- CLI
def _write_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def find_b1_events(runs_dir, run_order=None) -> list:
    """events.csv of the B1 runs the analysis uses (campaign_runs), in run order."""
    return [os.path.join(x['rundir'], 'events.csv') for x in campaign_runs(runs_dir, run_order)
            if x['cond'] == 'B1']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', default=None, help="the driver's --out folder (attempts.csv, runs/), for 2b and 3")
    ap.add_argument('--run-order', default=None, help='frozen run_order.csv (default <runs>/run_order.csv)')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--spacings', default='5,6,8')
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    lines = ['Offline sensitivity analyses (descriptive)', '']

    # 1 building heights
    fcfg = yaml.safe_load(open(os.path.join(REALMAP, 'scene_factory_hitech.yaml')))
    h = count_building_heights(os.path.join(REALMAP, 'raw', 'hitech.json'), fcfg)
    _write_csv(os.path.join(a.out, 'building_heights.csv'),
               ['category', 'n', 'height_m'],
               [['height_tag', h['height_tag'], 'OSM height'],
                ['levels_tag', h['levels_tag'], f"levels x {h['level_height']}"],
                ['defaulted_total', h['defaulted'], 'type height or default'],
                ['defaulted_at_default_height', h['defaulted_at_default_height'], h['default_height']],
                ['n_buildings', h['n_buildings'], '']])
    lines += ['1. Factory scene building heights (buildings extruded inside the window)',
              f"   buildings {h['n_buildings']}, height tag {h['height_tag']}, building:levels tag "
              f"{h['levels_tag']} (x {h['level_height']} m in the scene config), defaulted {h['defaulted']} "
              f"(of which at the {h['default_height']} m default {h['defaulted_at_default_height']}; "
              f"by type {json.dumps(h['defaulted_by_type'], sort_keys=True)})", '']

    # 2 tree spacing
    import exp_plan as E
    scene = yaml.safe_load(open(os.path.join(REALMAP, 'scenes', 'farm_nonmuang', 'scene.yaml')))
    pairs = farm_pairs(scene, E.SEEDS['farm_nonmuang'])
    spacings = [float(x) for x in a.spacings.split(',')]
    with tempfile.TemporaryDirectory() as tmp:
        objs = {}
        for s in spacings:
            if s == 6.0:
                objs[s] = json.load(open(os.path.join(REALMAP, 'scenes', 'farm_nonmuang', 'objects.json')))
            else:
                objs[s] = regenerate_farm_objects(s, tmp)
        n_trees = {s: sum(1 for o in objs[s]['objects'] if o['type'] == 'tree') for s in spacings}
        mets, summ = tree_spacing_sweep(scene, objs, pairs, baseline=6.0, workers=a.workers)
    _write_csv(os.path.join(a.out, 'tree_spacing.csv'),
               ['orchard_spacing_m', 'n_trees', 'n_pairs', 'n_unreachable', 'n_ratio', 'ratio_median',
                'ratio_p2_5', 'ratio_p97_5', 'path_median_m', 'n_path_changed_vs_6m'],
               [[s, n_trees[s], v['n_pairs'], v['n_unreachable'], v['n_ratio'], f"{v['ratio_median']:.4f}",
                 f"{v['ratio_p2_5']:.4f}", f"{v['ratio_p97_5']:.4f}", f"{v['path_median_m']:.2f}",
                 v['n_path_changed']] for s, v in sorted(summ.items())])
    lines += [f"2. Orchard tree spacing, farm scene, {len(pairs)} unique start->target and target->target "
              f"pairs of the 20 farm T15 plans (relay grid res {RELAY_RES} m, margin {RELAY_MARGIN} m)"]
    for s, v in sorted(summ.items()):
        lines.append(f"   {s:g} m: trees {n_trees[s]}, unreachable {v['n_unreachable']}, path/straight median "
                     f"{v['ratio_median']:.3f} (2.5% {v['ratio_p2_5']:.3f}, 97.5% {v['ratio_p97_5']:.3f}), "
                     f"median path {v['path_median_m']:.1f} m, pairs with path_m changed vs 6 m: {v['n_path_changed']}")
    lines.append('')

    # 3 cap scale
    if a.runs:
        evs = find_b1_events(a.runs, a.run_order)
        cs = cap_scale_overcap(evs)
        _write_csv(os.path.join(a.out, 'cap_scale.csv'), ['factor', 'runs', 'pairs', 'over', 'share'],
                   [[f, v['runs'], v['pairs'], v['over'], f"{v['share']:.4f}"] for f, v in sorted(cs.items())])
        sp = spacing_path_metrics(a.runs, spacings=tuple(spacings), objects_by_spacing=objs, workers=a.workers,
                                  run_order=a.run_order)
        _write_csv(os.path.join(a.out, 'spacing_path_metrics.csv'),
                   ['orchard_spacing_m', 'cond', 'n_runs', 'n_assign', 'executed_path_violations',
                    'hidden_over_cap', 'runs_with_violation', 'runs_with_hidden'],
                   [[x['spacing'], x['cond'], x['n_runs'], x['n_assign'], x['executed_path_violations'],
                     x['hidden_over_cap'], x['runs_with_violation'], x['runs_with_hidden']]
                    for x in sorted(sp['summary'], key=lambda x: (x['spacing'], x['cond']))])
        _write_csv(os.path.join(a.out, 'spacing_path_metrics_per_run.csv'),
                   ['orchard_spacing_m', 'cond', 'run', 'n_assign', 'executed_path_violations', 'hidden_over_cap'],
                   [[x['spacing'], x['cond'], x['run'], x['n_assign'], x['executed_path_violations'],
                     x['hidden_over_cap']] for x in sp['per_run']])
        lines += [f"2b. Orchard spacing on executed farm assignments: {sp['n_runs']} farm runs used, "
                  f"{sp['n_skipped']} skipped (no COMPLETE/ABORT row or empty log)"]
        for x in sorted(sp['summary'], key=lambda x: (x['spacing'], x['cond'])):
            lines.append(f"   {x['spacing']:g} m {x['cond']}: runs {x['n_runs']}, commands {x['n_assign']}, "
                         f"path > cap {x['executed_path_violations']} ({x['runs_with_violation']} runs), "
                         f"hidden_over_cap {x['hidden_over_cap']} ({x['runs_with_hidden']} runs)")
        lines.append('')
        lines += [f'3. Cap scale, {len(evs)} B1 events.csv files']
        for f, v in sorted(cs.items()):
            lines.append(f"   x{f:g}: {v['over']} of {v['pairs']} capped-drone/target pairs over the cap "
                         f"(share {v['share']:.3f}, {v['runs']} runs)")
    else:
        lines += ['2b. Spacing on executed assignments and 3. Cap scale: skipped (no --runs given)']
    with open(os.path.join(a.out, 'offline_sensitivity.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
