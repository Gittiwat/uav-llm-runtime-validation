import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from real_map.global_path import build_grid, segment_free, plan_path, path_length  # noqa: E402

SX, SY = 60.0, 40.0
WALL = {'type': 'prism', 'h': 10.0, 'poly': [[-2, -15], [2, -15], [2, 20], [-2, 20]]}


def blocked(g, x, y):
    i = int((y - g.y0) // g.res)
    j = int((x - g.x0) // g.res)
    return bool(g.occ[i, j])


def test_wall_cells_blocked_with_margin():
    g = build_grid([WALL], SX, SY, 1.0, 3.0)
    assert blocked(g, 0.0, 0.0)
    assert blocked(g, 4.5, 0.0)
    assert not blocked(g, 6.5, 0.0)


def test_tree_blocked():
    g = build_grid([{'type': 'tree', 'x': 10.0, 'y': 10.0, 'crown_r': 2.0}], SX, SY, 1.0, 3.0)
    assert blocked(g, 14.5, 10.0)
    assert not blocked(g, 15.5, 10.0)


def test_unknown_type_raises():
    with pytest.raises(ValueError, match='cylinder'):
        build_grid([{'type': 'cylinder'}], SX, SY, 1.0, 3.0)


def test_straight_when_clear():
    g = build_grid([WALL], SX, SY, 1.0, 3.0)
    assert plan_path(g, (-20.0, -18.5), (20.0, -18.5)) == [(20.0, -18.5)]


def test_detours_around_wall():
    g = build_grid([WALL], SX, SY, 1.0, 3.0)
    start, goal = (-20.0, 0.0), (20.0, 0.0)
    wp = plan_path(g, start, goal)
    assert wp is not None
    assert wp[-1] == (20.0, 0.0)
    pts = [start] + wp
    assert all(segment_free(g, a, b) for a, b in zip(pts, pts[1:]))
    assert path_length(start, wp) > 40.0


def test_start_inside_margin_snaps():
    g = build_grid([WALL], SX, SY, 1.0, 3.0)
    assert plan_path(g, (3.5, 0.0), (20.0, 0.0)) is not None


def test_enclosed_goal_returns_none():
    box = [
        {'type': 'prism', 'h': 10, 'poly': [[14, -6], [26, -6], [26, -5], [14, -5]]},
        {'type': 'prism', 'h': 10, 'poly': [[14, 5], [26, 5], [26, 6], [14, 6]]},
        {'type': 'prism', 'h': 10, 'poly': [[14, -6], [15, -6], [15, 6], [14, 6]]},
        {'type': 'prism', 'h': 10, 'poly': [[25, -6], [26, -6], [26, 6], [25, 6]]},
    ]
    g = build_grid(box, SX, SY, 1.0, 3.0)
    assert plan_path(g, (-20.0, 0.0), (20.0, 0.0)) is None
