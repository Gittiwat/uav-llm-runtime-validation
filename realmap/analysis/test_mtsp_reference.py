import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mtsp_reference as M  # noqa: E402


def _matrix(pts):
    return [[int(round(100 * abs(a - b))) for b in pts] for a in pts]


def test_four_collinear_targets_known_optimum():
    # 3 vehicles all start at 0, targets at 1..4 m on a line: one vehicle goes to 4 and passes all
    pts = [0, 0, 0, 1, 2, 3, 4]
    total, status = M.solve_open_mtsp(_matrix(pts), 3, time_limit_s=2)
    assert total == 400 and status == 'ROUTING_SUCCESS'


def test_two_sided_targets_use_two_vehicles():
    pts = [0, 0, 0, -2, -1, 3, 4]
    total, _ = M.solve_open_mtsp(_matrix(pts), 3, time_limit_s=2)
    assert total == 600


def test_plan_on_empty_scene_matches_euclidean():
    scene = {'map_size_x': 100.0, 'map_size_y': 40.0,
             'starts': [{'x': -45.0, 'y': 0.0}] * 3}
    targets = [{'x': -45.0 + k, 'y': 0.0} for k in (10, 20, 30, 40)]
    out = M.solve_plan([], scene, targets, time_limit_s=2, workers=1)
    assert out['mtsp_total_m'] == pytest.approx(40.0, abs=0.05)
    assert out['status'] == 'ROUTING_SUCCESS' and out['n_unreachable'] == 0
