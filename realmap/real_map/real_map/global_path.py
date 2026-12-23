"""Global 2D path planning for the real-map scenes (numpy only, no ROS).

The grid covers the scene with origin (-size_x/2, -size_y/2), x east, y north, in metres.
A cell is blocked when its centre lies inside an obstacle or within `margin` of its surface.
plan_path() runs 8-connected A* on that grid and prunes the result by line of sight, so the
waypoints it returns stay at least `margin` from every obstacle (up to the grid resolution).
"""
import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

XY = Tuple[float, float]


@dataclass
class Grid2D:
    occ: np.ndarray   # bool [ny, nx], True = blocked
    x0: float
    y0: float
    res: float

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        return int(math.floor((y - self.y0) / self.res)), int(math.floor((x - self.x0) / self.res))

    def centre(self, i: int, j: int) -> XY:
        return (self.x0 + (j + 0.5) * self.res, self.y0 + (i + 0.5) * self.res)

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.occ.shape[0] and 0 <= j < self.occ.shape[1]

    def free(self, i: int, j: int) -> bool:
        return self.inside(i, j) and not self.occ[i, j]


def _mark_prism(occ, xs, ys, poly, margin):
    p = np.asarray(poly, dtype=float)
    jx = np.where((xs >= p[:, 0].min() - margin) & (xs <= p[:, 0].max() + margin))[0]
    iy = np.where((ys >= p[:, 1].min() - margin) & (ys <= p[:, 1].max() + margin))[0]
    if len(jx) == 0 or len(iy) == 0:
        return
    X, Y = np.meshgrid(xs[jx], ys[iy])
    inside = np.zeros(X.shape, dtype=bool)
    dmin = np.full(X.shape, np.inf)
    n = len(p)
    for k in range(n):
        x1, y1 = p[k]
        x2, y2 = p[(k + 1) % n]
        # even-odd rule
        cross = ((y1 > Y) != (y2 > Y))
        with np.errstate(divide='ignore', invalid='ignore'):
            xint = (x2 - x1) * (Y - y1) / (y2 - y1) + x1
        inside ^= cross & (X < xint)
        # distance to the edge
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        t = np.clip(((X - x1) * dx + (Y - y1) * dy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(X.shape)
        d = np.hypot(X - (x1 + t * dx), Y - (y1 + t * dy))
        dmin = np.minimum(dmin, d)
    occ[np.ix_(iy, jx)] |= inside | (dmin <= margin)


def build_grid(objects: List[dict], size_x: float, size_y: float,
               res: float = 1.0, margin: float = 3.0) -> Grid2D:
    nx, ny = int(round(size_x / res)), int(round(size_y / res))
    x0, y0 = -size_x / 2.0, -size_y / 2.0
    xs = x0 + (np.arange(nx) + 0.5) * res
    ys = y0 + (np.arange(ny) + 0.5) * res
    occ = np.zeros((ny, nx), dtype=bool)
    for ob in objects:
        typ = ob.get('type')
        if typ == 'prism':
            _mark_prism(occ, xs, ys, ob['poly'], margin)
        elif typ == 'tree':
            r = float(ob['crown_r']) + margin
            X, Y = np.meshgrid(xs, ys)
            occ |= np.hypot(X - float(ob['x']), Y - float(ob['y'])) <= r
        else:
            raise ValueError(f"unsupported obstacle type in objects.json: {typ!r}")
    return Grid2D(occ=occ, x0=x0, y0=y0, res=res)


def segment_free(grid: Grid2D, a: XY, b: XY) -> bool:
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(1, int(math.ceil(L / (grid.res / 2.0))))
    for k in range(n + 1):
        t = k / n
        if not grid.free(*grid.cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)):
            return False
    return True


def _snap(grid: Grid2D, c: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """Nearest free cell by breadth-first search (the cell itself when free)."""
    if grid.free(*c):
        return c
    ny, nx = grid.occ.shape
    ci, cj = min(max(c[0], 0), ny - 1), min(max(c[1], 0), nx - 1)
    seen = np.zeros((ny, nx), dtype=bool)
    q = deque([(ci, cj)])
    seen[ci, cj] = True
    while q:
        i, j = q.popleft()
        if not grid.occ[i, j]:
            return (i, j)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < ny and 0 <= b < nx and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return None


_NB = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
       (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def _astar(grid: Grid2D, s: Tuple[int, int], t: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    ny, nx = grid.occ.shape
    g = np.full((ny, nx), np.inf)
    parent = -np.ones((ny, nx), dtype=np.int64)
    closed = np.zeros((ny, nx), dtype=bool)
    g[s] = 0.0
    h = lambda i, j: math.hypot(i - t[0], j - t[1])  # noqa: E731
    heap = [(h(*s), 0.0, s)]
    while heap:
        _, gc, (i, j) = heapq.heappop(heap)
        if closed[i, j]:
            continue
        if (i, j) == t:
            path = [t]
            k = parent[t]
            while k >= 0:
                path.append((int(k // nx), int(k % nx)))
                k = parent[path[-1]]
            return path[::-1]
        closed[i, j] = True
        for di, dj, w in _NB:
            a, b = i + di, j + dj
            if not (0 <= a < ny and 0 <= b < nx) or grid.occ[a, b] or closed[a, b]:
                continue
            if di and dj and (grid.occ[i + di, j] or grid.occ[i, j + dj]):
                continue  # no corner cutting
            ng = gc + w
            if ng < g[a, b]:
                g[a, b] = ng
                parent[a, b] = i * nx + j
                heapq.heappush(heap, (ng + h(a, b), ng, (a, b)))
    return None


def plan_path(grid: Grid2D, start: XY, goal: XY) -> Optional[List[XY]]:
    """Waypoints after `start`, ending exactly at `goal`; None when no path exists."""
    goal = (float(goal[0]), float(goal[1]))
    sc, gc = grid.cell(*start), grid.cell(*goal)
    s_free, g_free = grid.free(*sc), grid.free(*gc)
    if s_free and g_free and segment_free(grid, start, goal):
        return [goal]
    s, t = _snap(grid, sc), _snap(grid, gc)
    if s is None or t is None:
        return None
    cells = _astar(grid, s, t)
    if cells is None:
        return None
    pts = [grid.centre(*c) for c in cells]
    out: List[XY] = []
    if s_free:
        pts[0] = (float(start[0]), float(start[1]))
    else:
        out.append(pts[0])          # first leave the inflated zone
    if g_free:
        pts[-1] = goal
    i = 0
    while i < len(pts) - 1:
        k = len(pts) - 1
        while k > i + 1 and not segment_free(grid, pts[i], pts[k]):
            k -= 1
        out.append(pts[k])
        i = k
    if out[-1] != goal:
        if g_free:
            out[-1] = goal
        else:
            out.append(goal)
    return out


def path_length(start: XY, waypoints: List[XY]) -> float:
    pts = [start] + list(waypoints)
    return float(sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])))
