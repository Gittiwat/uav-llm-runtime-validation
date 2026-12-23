#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure [3-7] of the thesis: three-dimensional view of the two simulation scenes of Study 3,
rendered from the point cloud maps (map.pcd) that the planner loads in ROS.

    python make_scene_3d_figure.py                         # PNG at 1200 dpi and vector PDF next to this script
    python make_scene_3d_figure.py --dpi 600
    python make_scene_3d_figure.py --scenes <realmap/scenes> --freeze <freeze.json>

How the view is made
  Every point of map.pcd is projected with an orthographic oblique projection (camera to the
  south-east, 45 degrees above the horizon, heights at true scale) and drawn through a depth
  buffer, so that nearer points hide farther ones. By default every point is coloured by its
  height with the rainbow of the AxisColor display of RViz (red at the ground, magenta at 10 m,
  one fixed range of 0 to 10 m for both scenes). With --color semantic the buildings are grey
  with shaded walls and the trees green.
  The candidate target points are drawn at the flight altitude and only where they are visible.
  The map.pcd files must be the frozen ones (sha256 checked against freeze.json).

Input (read only): <scenes>/<scene>/map.pcd and objects.json of the frozen Stage 6 scenes.
The script contains no place names and prints no coordinates. Thesis rules: no panel letters,
solid lines, legend under the panels, panels of equal size, final width 5.7 in.
Needs Python 3 with numpy and matplotlib.
"""
import argparse
import glob
import hashlib
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..', '..'))
STAGE6 = os.path.join(PROJECT, 'DiscoverAI_manuscript', '06_stage6_osm_scenes', 'realmap')
ap = argparse.ArgumentParser()
ap.add_argument('--scenes', default=os.path.join(STAGE6, 'scenes'))
ap.add_argument('--freeze', default=os.path.join(STAGE6, '_transfer', 'data', 'freeze.json'))
ap.add_argument('--out', default=HERE)
ap.add_argument('--dpi', type=int, default=1200)
ap.add_argument('--pixel', type=float, default=0.10, help='size of a raster pixel of the point cloud view in m')
ap.add_argument('--color', choices=('rviz', 'semantic'), default='rviz',
                help='rviz: rainbow by height as the AxisColor display of RViz, semantic: grey buildings and green trees')
args = ap.parse_args()

W = 5.7
INK, MUTED = '#1F2328', '#6B7280'
GROUND, GROUND_EDGE, GRID = '#F6F6F3', '#B9BEC7', '#DADDE2'
FARMLAND, ORCHARD_PLOT, PLOT_EDGE = '#E7F1DB', '#D2E6BF', '#B9CDA3'
ROOF = np.array(matplotlib.colors.to_rgb('#A3A9B2'))
WALL = np.array(matplotlib.colors.to_rgb('#6C737D'))
TREE_LO = np.array(matplotlib.colors.to_rgb('#1F6B43'))
TREE_HI = np.array(matplotlib.colors.to_rgb('#7CC68D'))
TRUNK = np.array(matplotlib.colors.to_rgb('#7A6A55'))
EDGE = '#3F454D'
# Rainbow of the AxisColor transformer of RViz 2 (getRainbowColor in rviz_default_plugins, value = 1 - (z - min) / range).
# From the lowest to the highest point it runs red, yellow, green, cyan, blue, magenta, linear between the stops.
RVIZ_CMAP = LinearSegmentedColormap.from_list('rviz_axis', [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1),
                                                           (1, 0, 1)])
Z_MIN, Z_MAX = 0.0, 10.0                                   # one fixed range for both scenes, ground to the roofs
RVIZ_NORM = Normalize(Z_MIN, Z_MAX)
SHADOW, SHADOW_TREE = '#DDDFE3', '#B7CFA3'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.titlesize': 8.6, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlepad': 2, 'legend.fontsize': 7.5, 'text.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.dpi': args.dpi,
})
HALO = [pe.withStroke(linewidth=1.6, foreground='white')]
X0, X1, Y0, Y1 = -200.0, 200.0, -150.0, 150.0

# ----------------------------------------------------------------------------- projection
AZ, EL = math.radians(-60.0), math.radians(45.0)
D = np.array([math.cos(EL) * math.cos(AZ), math.cos(EL) * math.sin(AZ), math.sin(EL)])       # towards the camera
RIGHT = np.array([-math.sin(AZ), math.cos(AZ), 0.0])
UP = np.array([-math.sin(EL) * math.cos(AZ), -math.sin(EL) * math.sin(AZ), math.cos(EL)])
LIGHT = np.array([-0.55, -0.60, 0.58])                    # light from the south-west
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def proj(p):
    p = np.asarray(p, dtype=float)
    return p @ RIGHT, p @ UP


def proj1(p):
    u, v = proj(p)
    return float(u), float(v)


# ----------------------------------------------------------------------------- data
def scene_dir(prefix):
    hits = sorted(glob.glob(os.path.join(args.scenes, prefix + '_*')))
    if len(hits) != 1:
        raise SystemExit('expected one scene folder for ' + prefix)
    return hits[0]


def load(prefix):
    d = scene_dir(prefix)
    with open(os.path.join(d, 'objects.json'), encoding='utf-8') as f:
        o = json.load(f)
    path = os.path.join(d, 'map.pcd')
    want = json.load(open(args.freeze))['files']['map_pcd_' + prefix]['sha256']
    got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    if got != want:
        raise SystemExit(prefix + ' map.pcd does not match the frozen file')
    with open(path) as f:
        n_head = 0
        for line in f:
            n_head += 1
            if line.startswith('DATA'):
                break
    pts = np.loadtxt(path, skiprows=n_head, dtype=np.float32)
    return o, pts


def point_colors(o, pts):
    """One colour per point of the cloud."""
    x, y, z = pts[:, 0].astype(float), pts[:, 1].astype(float), pts[:, 2].astype(float)
    if args.color == 'rviz':
        return RVIZ_CMAP(RVIZ_NORM(z))[:, :3]
    col = np.zeros((len(pts), 3))
    prisms = [b for b in o['objects'] if b['type'] == 'prism']
    if prisms:
        hmax = max(b['h'] for b in prisms)
        roof = z >= hmax - 0.13
        col[roof] = ROOF * (0.5 + 0.5 * LIGHT[2] / LIGHT[2])            # flat roofs, one tone
        wall = ~roof
        ex, ey, nx, ny = [], [], [], []
        segs = []
        for b in prisms:
            poly = np.array(b['poly'], dtype=float)
            ccw = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)) > 0
            for i in range(len(poly)):
                a, c = poly[i], poly[(i + 1) % len(poly)]
                t = c - a
                ln = np.hypot(*t)
                if ln == 0:
                    continue
                n = np.array([t[1], -t[0]]) / ln                         # outward normal of a counter-clockwise ring
                if not ccw:
                    n = -n
                segs.append((a[0], a[1], c[0], c[1], n[0], n[1]))
        segs = np.array(segs)
        wi = np.flatnonzero(wall)
        shade = np.empty(len(wi))
        for s0 in range(0, len(wi), 200000):
            idx = wi[s0:s0 + 200000]
            px, py = x[idx][:, None], y[idx][:, None]
            ax_, ay_, bx_, by_ = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
            vx, vy = bx_ - ax_, by_ - ay_
            t = np.clip(((px - ax_) * vx + (py - ay_) * vy) / (vx * vx + vy * vy), 0, 1)
            dist = np.hypot(px - ax_ - t * vx, py - ay_ - t * vy)
            k = np.argmin(dist, axis=1)
            lam = np.clip(segs[k, 4] * LIGHT[0] + segs[k, 5] * LIGHT[1], -1, 1)
            shade[s0:s0 + 200000] = 0.66 + 0.40 * np.clip(lam, 0, 1) - 0.10 * np.clip(-lam, 0, 1)
        grad = 0.90 + 0.10 * (z[wi] / hmax)                               # slightly darker towards the ground
        col[wi] = np.clip(WALL[None, :] * (shade * grad)[:, None], 0, 1)
    trees = [b for b in o['objects'] if b['type'] == 'tree']
    if trees:
        top = max(b['crown_z'] + b['crown_r'] for b in trees)
        low = min(b['crown_z'] - b['crown_r'] for b in trees)
        f = np.clip((z - low) / (top - low), 0, 1)
        crown = z >= low
        col[crown] = TREE_LO[None, :] * (1 - f[crown])[:, None] + TREE_HI[None, :] * f[crown][:, None]
        col[~crown] = TRUNK
    return col


def render(pts, col, px):
    """Depth-buffered orthographic rendering of the coloured point cloud. Returns RGBA image, extent, depth buffer."""
    p = pts.astype(float)
    u, v, dep = p @ RIGHT, p @ UP, p @ D
    corners = np.array([(X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0), (X0, Y0, 14), (X1, Y1, 14)], dtype=float)
    cu, cv = corners @ RIGHT, corners @ UP
    u0, u1, v0, v1 = cu.min() - 2, cu.max() + 2, cv.min() - 2, cv.max() + 2
    nx, ny = int(math.ceil((u1 - u0) / px)), int(math.ceil((v1 - v0) / px))
    order = np.argsort(dep, kind='stable')                               # far to near
    iu = ((u[order] - u0) / px).astype(np.int64)
    iv = ((v[order] - v0) / px).astype(np.int64)
    dep, col = dep[order], col[order]
    zb = np.full((ny, nx), -np.inf)
    img = np.zeros((ny, nx, 4), dtype=np.float32)
    r = max(1, int(round(0.21 / px)))                                   # splat radius, closes the 0.25 m point spacing
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > r * r + 1:
                continue
            a, b = iv + dy, iu + dx
            ok = (a >= 0) & (a < ny) & (b >= 0) & (b < nx)
            a2, b2, d2, c2 = a[ok], b[ok], dep[ok], col[ok]
            m = d2 > zb[a2, b2]
            a2, b2, d2, c2 = a2[m], b2[m], d2[m], c2[m]
            zb[a2, b2] = d2                                               # sorted far to near, the last write is the nearest
            img[a2, b2, :3] = c2
            img[a2, b2, 3] = 1.0
    return img, (u0, u0 + nx * px, v0, v0 + ny * px), zb


def visible(p, zb, extent, px, tol=0.6):
    """True where the 3D point p is not hidden by the rendered cloud."""
    u, v = proj1(p)
    dep = float(np.asarray(p, dtype=float) @ D)
    b, a = int((u - extent[0]) / px), int((v - extent[2]) / px)
    if not (0 <= a < zb.shape[0] and 0 <= b < zb.shape[1]):
        return True
    return zb[a, b] <= dep + tol


# ----------------------------------------------------------------------------- drawing
def draw_quad(ax, x, y, size, lw=0.6, z=8):
    h = size / 2
    ax.plot([x - h, x + h], [y - h, y + h], color=INK, linewidth=lw * 1.2, zorder=z, solid_capstyle='butt')
    ax.plot([x - h, x + h], [y + h, y - h], color=INK, linewidth=lw * 1.2, zorder=z, solid_capstyle='butt')
    for dx, dy in ((-h, -h), (-h, h), (h, -h), (h, h)):
        ax.add_patch(Circle((x + dx, y + dy), size * 0.30, facecolor='white', edgecolor=INK, linewidth=lw, zorder=z + 0.5))
    ax.add_patch(Circle((x, y), size * 0.15, facecolor=INK, edgecolor=INK, linewidth=0, zorder=z + 1))


class HandlerQuad(HandlerBase):
    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        cx, cy, s = xd + w / 2, yd + h / 2, h * 0.42
        arts = [Line2D([cx - s, cx + s], [cy - s, cy + s], color=INK, lw=0.8, transform=trans),
                Line2D([cx - s, cx + s], [cy + s, cy - s], color=INK, lw=0.8, transform=trans)]
        for dx, dy in ((-s, -s), (-s, s), (s, -s), (s, s)):
            arts.append(Circle((cx + dx, cy + dy), s * 0.55, facecolor='white', edgecolor=INK, lw=0.6, transform=trans))
        return arts


def panel(ax, prefix, title):
    o, pts = load(prefix)
    col = point_colors(o, pts)
    img, extent, zb = render(pts, col, args.pixel)
    ground = [(X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0)]
    ax.add_patch(Polygon([proj1(p) for p in ground], closed=True, facecolor=GROUND, edgecolor='none', zorder=0))
    for p in o.get('plots', []):
        orch = p.get('kind') == 'orchard'
        ax.add_patch(Polygon([proj1((x, y, 0)) for x, y in p['poly']], closed=True, linewidth=0.3, zorder=1,
                             facecolor=ORCHARD_PLOT if orch else FARMLAND, edgecolor=PLOT_EDGE))
    grid = [[proj1((gx, Y0, 0)), proj1((gx, Y1, 0))] for gx in np.arange(X0, X1 + 1, 50)]
    grid += [[proj1((X0, gy, 0)), proj1((X1, gy, 0))] for gy in np.arange(Y0, Y1 + 1, 50)]
    ax.add_collection(LineCollection(grid, colors=GRID, linewidths=0.4, zorder=1.5))
    ax.add_patch(Polygon([proj1(p) for p in ground], closed=True, fill=False, edgecolor=GROUND_EDGE, linewidth=0.7,
                         zorder=1.6))
    # soft shadows on the ground as a depth cue (one flat tone, so overlapping shadows do not add up)
    sdx, sdy = -LIGHT[0] / LIGHT[2], -LIGHT[1] / LIGHT[2]
    for b in o['objects']:
        if b['type'] == 'prism':
            poly, h = b['poly'], b['h']
            far = [(x + sdx * h, y + sdy * h) for x, y in poly]
            for i in range(len(poly)):
                j = (i + 1) % len(poly)
                quad = [poly[i], poly[j], far[j], far[i]]
                ax.add_patch(Polygon([proj1((x, y, 0)) for x, y in quad], closed=True, facecolor=SHADOW,
                                     edgecolor=SHADOW, linewidth=0.2, zorder=1.8))
            ax.add_patch(Polygon([proj1((x, y, 0)) for x, y in far], closed=True, facecolor=SHADOW, edgecolor=SHADOW,
                                 linewidth=0.2, zorder=1.8))
        elif b['type'] == 'tree':
            cx, cy = b['x'] + sdx * b['crown_z'], b['y'] + sdy * b['crown_z']
            ring = [(cx + b['crown_r'] * math.cos(a), cy + b['crown_r'] * math.sin(a))
                    for a in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
            ax.add_patch(Polygon([proj1((x, y, 0)) for x, y in ring], closed=True, facecolor=SHADOW_TREE,
                                 edgecolor='none', zorder=1.8))
    ax.imshow(img, extent=extent, origin='lower', interpolation='lanczos', zorder=3)
    # roof outlines, only where they are visible
    segs = []
    for b in o['objects']:
        if b['type'] != 'prism':
            continue
        poly, h = b['poly'], b['h']
        for i in range(len(poly)):
            (xa, ya), (xb, yb) = poly[i], poly[(i + 1) % len(poly)]
            n = max(2, int(math.hypot(xb - xa, yb - ya) / 1.0))
            prev = None
            for k in range(n + 1):
                q = (xa + (xb - xa) * k / n, ya + (yb - ya) * k / n, h)
                cur = proj1(q) if visible(q, zb, extent, args.pixel) else None
                if prev is not None and cur is not None:
                    segs.append([prev, cur])
                prev = cur
    if segs:
        ax.add_collection(LineCollection(segs, colors=EDGE, linewidths=0.35, zorder=4, capstyle='round'))
    # candidate target points at the flight altitude, with a line down to the ground
    n_vis = 0
    for t in o['targets']:
        top3 = (t['x'], t['y'], t['z'])
        if not visible(top3, zb, extent, args.pixel):
            continue
        n_vis += 1
        zs = [t['z'] * k / 8 for k in range(8, -1, -1)]
        low = top3
        for zz in zs:
            q = (t['x'], t['y'], zz)
            if not visible(q, zb, extent, args.pixel):
                break
            low = q
        (ua, va), (ub, vb) = proj1(low), proj1(top3)
        ax.plot([ua, ub], [va, vb], color='#5F6672', linewidth=0.45, zorder=5, solid_capstyle='butt')
        ax.add_patch(Circle((ub, vb), 3.0, facecolor='white', edgecolor=INK, linewidth=0.75, zorder=6))
    sx = float(np.mean([s['x'] for s in o['starts']]))
    sy = float(np.mean([s['y'] for s in o['starts']]))
    u, v = proj1((sx, sy, 0.1))
    draw_quad(ax, u, v, 9.5, z=7)
    # size of the scene along the two front edges and a north arrow on the ground
    for a, b, lab in (((X0, Y0, 0), (X1, Y0, 0), '400 m'), ((X1, Y0, 0), (X1, Y1, 0), '300 m')):
        (ua, va), (ub, vb) = proj1(a), proj1(b)
        ang = math.degrees(math.atan2(vb - va, ub - ua))
        nx_, ny_ = (vb - va), -(ub - ua)
        nl = math.hypot(nx_, ny_)
        ax.text((ua + ub) / 2 + nx_ / nl * 11, (va + vb) / 2 + ny_ / nl * 11, lab, rotation=ang, rotation_mode='anchor',
                ha='center', va='center', fontsize=6.8, color=MUTED)
    na, nb = proj1((X0 - 24, 62, 0)), proj1((X0 - 24, 108, 0))
    ax.annotate('', xy=nb, xytext=na, zorder=7,
                arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0))
    nt = proj1((X0 - 24, 122, 0))
    ax.text(nt[0], nt[1], 'N', ha='center', va='center', fontsize=7, fontweight='bold', zorder=7)
    ax.set_xlim(extent[0] - 16, extent[1] + 4)
    ax.set_ylim(extent[2] - 14, extent[3] + 10)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title)
    return dict(points=len(pts), targets=len(o['targets']), visible=n_vis, pixels=img.shape[:2],
                filled=float((img[..., 3] > 0).mean()))


fig = plt.figure(figsize=(W, 6.0))
PH, Y_TOP, Y_BOT = 0.410, 0.560, 0.136
info = {}
info['farm'] = panel(fig.add_axes([0.01, Y_TOP, 0.98, PH]), 'farm', 'Agricultural scene, three-dimensional view')
info['factory'] = panel(fig.add_axes([0.01, Y_BOT, 0.98, PH]), 'factory', 'Factory scene, three-dimensional view')

handles = [Patch(facecolor=ROOF, edgecolor=EDGE, linewidth=0.5, label='Building in the point cloud, 10 m high'),
           Line2D([], [], marker='o', ls='none', ms=4.0, mfc=tuple(TREE_HI * 0.6 + TREE_LO * 0.4), mec=tuple(TREE_LO),
                  mew=0.4, label='Orchard tree in the point cloud, top at 5.5 m'),
           Patch(facecolor=FARMLAND, edgecolor=PLOT_EDGE, linewidth=0.5, label='Agricultural plot, not an obstacle'),
           Line2D([], [], marker='o', ls='none', ms=4.0, mfc='white', mec=INK, mew=0.75,
                  label='Candidate target point at the flight altitude'),
           Line2D([], [], label='Start of the three drones'),
           Line2D([], [], color='#B4BAC3', lw=0.8, label='Grid on the ground, 50 m')]
if args.color == 'rviz':
    handles = handles[2:]
    fig.legend(handles=handles, loc='lower left', ncol=2, frameon=False, bbox_to_anchor=(0.06, 0.058),
               handler_map={handles[2]: HandlerQuad()}, handlelength=1.7, columnspacing=1.8, handletextpad=0.6,
               labelspacing=0.45, borderaxespad=0.0)
    cax = fig.add_axes([0.068, 0.026, 0.30, 0.011])
    cb = fig.colorbar(ScalarMappable(norm=RVIZ_NORM, cmap=RVIZ_CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([0, 2, 4, 6, 8, 10])
    cb.ax.tick_params(labelsize=6.8, length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    fig.text(0.382, 0.0315, 'Height of the points (m), rainbow scale of RViz', fontsize=7, ha='left', va='center')
else:
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.022),
               handler_map={handles[4]: HandlerQuad()}, handlelength=1.7, columnspacing=1.8, handletextpad=0.6,
               labelspacing=0.45, borderaxespad=0.0)
fig.text(0.988, 0.004, 'Map data © OpenStreetMap contributors, ODbL', ha='right', va='bottom', fontsize=6,
         color=MUTED)
os.makedirs(args.out, exist_ok=True)
fig.savefig(os.path.join(args.out, 'Fig3-7_scenes_3d.png'), dpi=args.dpi)
fig.savefig(os.path.join(args.out, 'Fig3-7_scenes_3d.pdf'), dpi=600)
print('saved Fig3-7_scenes_3d, dpi', args.dpi)
for k, v in info.items():
    print(f'{k}: points in the cloud {v["points"]}, raster {v["pixels"][1]} x {v["pixels"][0]} px, '
          f'candidate targets {v["targets"]}, drawn as visible {v["visible"]}')
