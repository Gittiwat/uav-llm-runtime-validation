import json
import math
import os
import sys

import pytest
import yaml

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..'))
from real_map.global_path import build_grid, plan_path, segment_free, path_length  # noqa: E402

SCENES = os.path.abspath(os.path.join(HERE, '..', '..', 'scenes'))


@pytest.mark.parametrize('scene', ['factory_hitech', 'farm_nonmuang'])
def test_all_targets_reachable(scene):
    d = os.path.join(SCENES, scene)
    sc = yaml.safe_load(open(os.path.join(d, 'scene.yaml')))
    objs = json.load(open(os.path.join(d, 'objects.json')))['objects']
    g = build_grid(objs, sc['map_size_x'], sc['map_size_y'], 1.0, 3.0)
    ratios, failed, unsafe = [], [], []
    for si, s in enumerate(sc['starts']):
        a = (s['x'], s['y'])
        for ti, t in enumerate(sc['targets']):
            b = (t['x'], t['y'])
            wp = plan_path(g, a, b)
            if wp is None:
                failed.append((si, ti))
                continue
            pts = [a] + wp
            if not all(segment_free(g, p, q) for p, q in zip(pts, pts[1:])):
                unsafe.append((si, ti))
            ratios.append(path_length(a, wp) / math.hypot(b[0] - a[0], b[1] - a[1]))
    r = sorted(ratios)
    print(f"\n{scene}: pairs {len(sc['starts']) * len(sc['targets'])}, found {len(r)}, "
          f"ratio path/straight min {r[0]:.3f} median {r[len(r) // 2]:.3f} max {r[-1]:.3f}, "
          f"ratio>1.01 in {sum(x > 1.01 for x in r)} pairs")
    assert not failed, f'no path for (start, target) {failed}'
    assert not unsafe, f'segment inside margin for (start, target) {unsafe}'
