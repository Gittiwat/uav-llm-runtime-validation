"""Obstacle-aware 2D shortest path for SPL's ``ell_i`` (Anderson 2018, Eq.1).

The field is a random-forest of obstacles, so Anderson explicitly advises AGAINST
using Euclidean distance for the shortest-path reference. We therefore compute
``ell_i`` as the length of a 2D **any-angle shortest path (Theta\\*)** on an
occupancy grid built from the ground-truth obstacle cloud
(``/map_generator/global_cloud``), projected to the (x, y) plane.

Why Theta\\* and not plain grid A\\*: an 8-connected A\\* returns the *octile*
distance, which overestimates the true Euclidean shortest path by up to ~8% on
diagonal routes. That would corrupt SPL (``ell_i`` must be the true shortest
path). Theta\\* performs line-of-sight parent relaxation, so its path length
reduces to the true Euclidean distance in open space and stays near-optimal when
detouring around obstacles.

Grid resolution, obstacle inflation (~drone radius) and grid bounds come from
``config/stage3.yaml`` (section ``spl``) — no magic numbers here.

This module is pure/offline (used by ``metrics.py``); it does not import rclpy.
"""

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

try:
    from scipy.ndimage import binary_dilation
    _HAVE_SCIPY = True
except Exception:  # noqa: BLE001
    _HAVE_SCIPY = False


class ObstacleMap:
    """2D occupancy grid + A* over the ground-truth obstacle cloud."""

    def __init__(
        self,
        obstacle_xy,            # iterable of (x, y) obstacle points (Nx2)
        grid_bounds: dict,
        resolution: float,
        inflation_radius: float,
        snap_search_radius: float = 1.0,
    ):
        self.res = float(resolution)
        self.x_min = float(grid_bounds['x_min'])
        self.y_min = float(grid_bounds['y_min'])
        self.x_max = float(grid_bounds['x_max'])
        self.y_max = float(grid_bounds['y_max'])
        self.nx = max(1, int(math.ceil((self.x_max - self.x_min) / self.res)))
        self.ny = max(1, int(math.ceil((self.y_max - self.y_min) / self.res)))
        self.snap_cells = max(0, int(round(snap_search_radius / self.res)))

        occ = np.zeros((self.nx, self.ny), dtype=bool)
        pts = np.asarray(list(obstacle_xy), dtype=float).reshape(-1, 2) \
            if obstacle_xy is not None else np.empty((0, 2))
        for x, y in pts:
            if self.x_min <= x < self.x_max and self.y_min <= y < self.y_max:
                i = int((x - self.x_min) / self.res)
                j = int((y - self.y_min) / self.res)
                occ[i, j] = True

        # Inflate obstacles by inflation_radius (disk structuring element).
        r_cells = int(math.ceil(inflation_radius / self.res))
        if r_cells > 0 and occ.any():
            occ = self._inflate(occ, r_cells)
        self.occ = occ
        self.inflation_radius = float(inflation_radius)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _inflate(occ: np.ndarray, r_cells: int) -> np.ndarray:
        size = 2 * r_cells + 1
        yy, xx = np.ogrid[-r_cells:r_cells + 1, -r_cells:r_cells + 1]
        disk = (xx * xx + yy * yy) <= (r_cells * r_cells)
        if _HAVE_SCIPY:
            return binary_dilation(occ, structure=disk)
        # Fallback: manual dilation (rarely needed; scipy is a dep).
        out = occ.copy()
        idx = np.argwhere(occ)
        nx, ny = occ.shape
        for i, j in idx:
            i0, i1 = max(0, i - r_cells), min(nx, i + r_cells + 1)
            j0, j1 = max(0, j - r_cells), min(ny, j + r_cells + 1)
            out[i0:i1, j0:j1] |= disk[
                (i0 - i + r_cells):(i1 - i + r_cells),
                (j0 - j + r_cells):(j1 - j + r_cells)]
        return out

    def _cell(self, x: float, y: float) -> Tuple[int, int]:
        i = int((x - self.x_min) / self.res)
        j = int((y - self.y_min) / self.res)
        i = min(max(i, 0), self.nx - 1)
        j = min(max(j, 0), self.ny - 1)
        return i, j

    def _center(self, i: int, j: int) -> Tuple[float, float]:
        return (self.x_min + (i + 0.5) * self.res,
                self.y_min + (j + 0.5) * self.res)

    def _free_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """Cell for (x,y); if occupied, snap to nearest free cell in radius."""
        i, j = self._cell(x, y)
        if not self.occ[i, j]:
            return i, j
        for r in range(1, self.snap_cells + 1):
            best = None
            best_d = None
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < self.nx and 0 <= jj < self.ny \
                            and not self.occ[ii, jj]:
                        d = di * di + dj * dj
                        if best_d is None or d < best_d:
                            best_d, best = d, (ii, jj)
            if best is not None:
                return best
        return None

    # ------------------------------------------------------------------ #
    def _line_of_sight(self, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        """Grid line-of-sight between two cells (Theta* / Bresenham supercover).

        Returns False if the segment between cell centres passes through any
        occupied cell (with corner-blocking, so it cannot slip between two
        diagonally-touching obstacles).
        """
        occ = self.occ
        x0, y0 = a
        x1, y1 = b
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1
        x, y = x0, y0
        if dx >= dy:
            err = dx // 2
            while x != x1:
                if occ[x, y]:
                    return False
                err -= dy
                if err < 0:
                    if occ[x, y] or occ[x + sx, y]:  # corner block
                        return False
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy // 2
            while y != y1:
                if occ[x, y]:
                    return False
                err -= dx
                if err < 0:
                    if occ[x, y] or occ[x, y + sy]:  # corner block
                        return False
                    x += sx
                    err += dy
                y += sy
        return not occ[x1, y1]

    def shortest_path_length(
        self, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]
    ) -> Optional[float]:
        """Theta* any-angle path length (m) between two world points.

        Returns None if unreachable. Reduces to true Euclidean distance when the
        endpoints have line-of-sight. If start/goal lands in an inflated cell, it
        is snapped to the nearest free cell first, and the small residual from the
        true endpoints to their snapped cell centres is added back.
        """
        s = self._free_cell(*start_xy)
        g = self._free_cell(*goal_xy)
        if s is None or g is None:
            return None
        if s == g:
            return math.hypot(start_xy[0] - goal_xy[0],
                              start_xy[1] - goal_xy[1])

        nx, ny, occ, res = self.nx, self.ny, self.occ, self.res

        def seg(a, b):  # world-length between two cell indices
            return res * math.hypot(a[0] - b[0], a[1] - b[1])

        def h(c):
            return res * math.hypot(c[0] - g[0], c[1] - g[1])

        g_score = {s: 0.0}
        parent = {s: s}
        open_heap = [(h(s), s)]
        closed = set()
        while open_heap:
            _, c = heapq.heappop(open_heap)
            if c == g:
                break
            if c in closed:
                continue
            closed.add(c)
            ci, cj = c
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = ci + di, cj + dj
                    n = (ni, nj)
                    if not (0 <= ni < nx and 0 <= nj < ny) or occ[ni, nj]:
                        continue
                    if di != 0 and dj != 0 and (occ[ci + di, cj] or occ[ci, cj + dj]):
                        continue  # no corner cutting
                    if n in closed:
                        continue
                    p = parent[c]
                    # Theta*: if parent(c) sees n, connect n straight to parent(c).
                    if self._line_of_sight(p, n):
                        cand_par, base = p, g_score[p]
                    else:
                        cand_par, base = c, g_score[c]
                    ng = base + seg(cand_par, n)
                    if ng < g_score.get(n, math.inf):
                        g_score[n] = ng
                        parent[n] = cand_par
                        heapq.heappush(open_heap, (ng + h(n), n))

        if g not in g_score:
            return None
        # Residual from true endpoints to their snapped cell centres.
        sc = self._center(*s)
        gcen = self._center(*g)
        resid = (math.hypot(start_xy[0] - sc[0], start_xy[1] - sc[1])
                 + math.hypot(goal_xy[0] - gcen[0], goal_xy[1] - gcen[1]))
        return g_score[g] + resid


def load_obstacle_xy(path: str) -> np.ndarray:
    """Load an Nx2 obstacle snapshot saved by the orchestrator (.npy)."""
    arr = np.load(path)
    return arr.reshape(-1, 2)
