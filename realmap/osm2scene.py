#!/usr/bin/env python3
"""Build an EGO-Swarm simulation scene from OpenStreetMap data.

Input   a scene YAML (window centre, size, assumed heights) and an OSM JSON file
        downloaded from the OSM API (map.json). Use --fetch to download it.
Output  in <out_dir>/<scene name>/
          map.pcd        obstacle point cloud in the local frame (x east, y north, z up, metres),
                         origin at the window centre, ready for /map_generator/global_cloud
          objects.json   the same obstacles as solid shapes (prisms, cylinders, trees, towers),
                         used by the 3D viewer and the 3D still image
          scene.yaml     map size, grid resolution, drone start positions, target pool
          meta.json      origin, counts, assumptions, OSM attribution
          preview.png    top-down view (obstacle height, plots, targets, starts), 300 dpi

Targets
  targets.mode: plots       survey points inside farmland and orchard plots (farm scenes)
  targets.mode: inspection  points beside buildings, tanks and chimneys at flight altitude (industrial scenes)

Data licence: OpenStreetMap data (c) OpenStreetMap contributors, ODbL 1.0.
No Google Maps content is used.

Usage
  python3 osm2scene.py scene_farm_nonmuang.yaml --osm raw/nonmuang.json --out scenes
  python3 osm2scene.py scene_factory_hitech.yaml --fetch --osm raw/hitech.json --out scenes
Requires numpy, scipy, shapely, pyproj, pyyaml, matplotlib.
"""
import argparse, json, math, os, urllib.request
import numpy as np, yaml
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import polygonize, unary_union


def fetch_osm(cfg, path):
    m = cfg['osm_margin_m']
    dlat = (cfg['size_y'] / 2 + m) / 110574.0
    dlon = (cfg['size_x'] / 2 + m) / (111320.0 * math.cos(math.radians(cfg['center_lat'])))
    bb = (cfg['center_lon'] - dlon, cfg['center_lat'] - dlat, cfg['center_lon'] + dlon, cfg['center_lat'] + dlat)
    url = 'https://api.openstreetmap.org/api/0.6/map.json?bbox=%.6f,%.6f,%.6f,%.6f' % bb
    req = urllib.request.Request(url, headers={'User-Agent': 'osm2scene research script'})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    open(path, 'wb').write(data)
    print('fetched', url, len(data), 'bytes')


def load_features(osm_path, to_xy):
    d = json.load(open(osm_path))['elements']
    nodes = {e['id']: to_xy(e['lon'], e['lat']) for e in d if e['type'] == 'node'}
    ways = {e['id']: e for e in d if e['type'] == 'way'}
    feats = []                                   # (tags, shapely geometry)
    for e in d:
        t = e.get('tags', {})
        if e['type'] == 'node' and t:
            feats.append((t, Point(nodes[e['id']])))
        elif e['type'] == 'way' and t:
            pts = [nodes[n] for n in e['nodes'] if n in nodes]
            if len(pts) < 2:
                continue
            closed = e['nodes'][0] == e['nodes'][-1] and len(pts) >= 4
            area_like = closed and ('building' in t or 'landuse' in t or t.get('natural') in ('water', 'wood')
                                    or t.get('leisure') or t.get('amenity')
                                    or t.get('man_made') in ('storage_tank', 'silo', 'chimney', 'water_tower',
                                                             'cooling_tower'))
            feats.append((t, Polygon(pts).buffer(0) if area_like else LineString(pts)))
        elif e['type'] == 'relation' and t.get('type') == 'multipolygon':
            outers = [LineString([nodes[n] for n in ways[m['ref']]['nodes'] if n in nodes])
                      for m in e['members'] if m['type'] == 'way' and m.get('role') == 'outer' and m['ref'] in ways]
            polys = list(polygonize([l for l in outers if len(l.coords) >= 2]))
            if polys:
                feats.append((t, unary_union(polys)))
    return feats


def polys_of(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [x for x in getattr(g, 'geoms', []) if isinstance(x, Polygon)]


def sample_line(coords, step):
    out = []
    for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        for k in range(n):
            out.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
    out.append(coords[-1])
    return np.array(out)


def extrude(poly, h, step):
    """Walls and flat roof of a prism with base poly and height h."""
    ring = sample_line(list(poly.exterior.coords), step)
    zs = np.arange(0.0, h + 1e-9, step)
    walls = np.column_stack([np.repeat(ring, len(zs), axis=0), np.tile(zs, len(ring))])
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, step), np.arange(miny, maxy, step))
    cand = np.column_stack([gx.ravel(), gy.ravel()])
    roof = cand[contains_xy(poly, cand[:, 0], cand[:, 1])]
    roof = np.column_stack([roof, np.full(len(roof), h)])
    return np.vstack([walls, roof])


def cylinder(x, y, r, h, step):
    """Wall and flat top of a vertical cylinder."""
    na = max(8, int(2 * math.pi * r / step))
    ang = np.linspace(0, 2 * math.pi, na, endpoint=False)
    zs = np.arange(0.0, h + 1e-9, step)
    wall = np.array([(x + r * math.cos(a), y + r * math.sin(a), z) for z in zs for a in ang])
    rr = np.arange(0.0, r, step)
    top = [(x, y, h)] + [(x + q * math.cos(a), y + q * math.sin(a), h) for q in rr[1:]
                         for a in np.linspace(0, 2 * math.pi, max(6, int(2 * math.pi * q / step)), endpoint=False)]
    return np.vstack([wall, np.array(top)])


def tree(x, y, tc, step):
    r, zc, tr = tc['crown_radius'], tc['crown_center'], tc['trunk_radius']
    n = max(30, int(4 * math.pi * r * r / (step * step)))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = math.pi * (1 + 5 ** 0.5) * i
    crown = np.column_stack([x + r * np.cos(th) * np.sin(phi), y + r * np.sin(th) * np.sin(phi), zc + r * np.cos(phi)])
    zt = np.arange(0.0, zc - r + 1e-9, step)
    ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)
    trunk = np.array([(x + tr * math.cos(a), y + tr * math.sin(a), z) for z in zt for a in ang]).reshape(-1, 3)
    return np.vstack([crown, trunk])


def frustum(x, y, b, t, h, step):
    """Hollow square frustum (lattice tower envelope)."""
    out = []
    for z in np.arange(0.0, h + 1e-9, step):
        s = b + (t - b) * z / h
        e = np.arange(-s, s + 1e-9, step)
        for c in e:
            out += [(x + c, y - s, z), (x + c, y + s, z), (x - s, y + c, z), (x + s, y + c, z)]
    return np.array(out)


def grid_points(poly, spacing, rng=None, jitter=0.0):
    minx, miny, maxx, maxy = poly.bounds
    gx, gy = np.meshgrid(np.arange(minx + spacing / 2, maxx, spacing), np.arange(miny + spacing / 2, maxy, spacing))
    p = np.column_stack([gx.ravel(), gy.ravel()])
    if rng is not None and jitter > 0:
        p = p + rng.uniform(-jitter, jitter, p.shape)
    return p[contains_xy(poly, p[:, 0], p[:, 1])]


def tag_height(t, default, level_height=3.0):
    """Height from the OSM height tag, else building:levels x level_height, else the default."""
    for k, mult in (('height', 1.0), ('building:levels', level_height)):
        if k in t:
            try:
                return float(str(t[k]).split()[0]) * mult, True
            except ValueError:
                pass
    return default, False


def r2(v):
    return round(float(v), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene'); ap.add_argument('--osm', required=True); ap.add_argument('--out', default='scenes')
    ap.add_argument('--fetch', action='store_true')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.scene))
    if a.fetch:
        fetch_osm(cfg, a.osm)
    tm = Transformer.from_crs('EPSG:4326', f"+proj=tmerc +lat_0={cfg['center_lat']} +lon_0={cfg['center_lon']} "
                              "+k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", always_xy=True)
    inv = Transformer.from_crs(tm.target_crs, 'EPSG:4326', always_xy=True)
    sx, sy, zmax, step = cfg['size_x'], cfg['size_y'], cfg['z_max'], cfg['point_step']
    win = box(-sx / 2, -sy / 2, sx / 2, sy / 2)
    feats = load_features(a.osm, lambda lon, lat: tm.transform(lon, lat))
    rng = np.random.default_rng(0)
    clouds, counts, plots, objects, inspect = [], {}, [], [], []
    hdef, htype, lvl = cfg['building_height_default'], cfg['building_height_by_type'], cfg['level_height']
    mm = cfg.get('man_made', {})
    n_bh_tag = 0

    def add(kind, pts, obj=None):
        if len(pts):
            clouds.append(pts); counts[kind] = counts.get(kind, 0) + 1
            if obj is not None:
                obj['kind'] = kind; objects.append(obj)

    def add_tree(kind, x, y):
        tc = cfg['tree']
        add(kind, tree(x, y, tc, step), {'type': 'tree', 'x': r2(x), 'y': r2(y), 'crown_r': tc['crown_radius'],
                                         'crown_z': tc['crown_center'], 'trunk_r': tc['trunk_radius']})

    for t, g in feats:
        if 'building' in t:
            for p in polys_of(g.intersection(win)):
                h = htype.get(t['building'], hdef)
                if 'height' in t:
                    try:
                        h = float(str(t['height']).split()[0]); n_bh_tag += 1
                    except ValueError:
                        pass
                elif 'building:levels' in t:
                    try:
                        h = float(t['building:levels']) * lvl; n_bh_tag += 1
                    except ValueError:
                        pass
                h = min(h, zmax)
                add('building', extrude(p, h, step),
                    {'type': 'prism', 'h': r2(h), 'poly': [[r2(x), r2(y)] for x, y in p.exterior.coords[:-1]],
                     'building': t['building']})
                inspect.append(p)
        elif t.get('man_made') in ('storage_tank', 'silo', 'water_tower', 'cooling_tower', 'chimney'):
            kind = t['man_made']; spec = mm.get(kind, {'radius': 3.0, 'height': 10.0})
            if isinstance(g, Point):
                if not win.contains(g):
                    continue
                cx, cy, r = g.x, g.y, spec['radius']
            else:
                gi = g.intersection(win)
                if gi.is_empty or gi.area < 1.0:
                    continue
                cx, cy, r = gi.centroid.x, gi.centroid.y, math.sqrt(gi.area / math.pi)
            h, _ = tag_height(t, spec['height'], lvl)
            h = min(h, zmax)
            add(kind, cylinder(cx, cy, r, h, step), {'type': 'cylinder', 'x': r2(cx), 'y': r2(cy), 'r': r2(r), 'h': r2(h)})
            inspect.append(Point(cx, cy).buffer(r))
        elif t.get('landuse') == 'orchard':
            for p in polys_of(g.intersection(win)):
                for x, y in grid_points(p.buffer(-1.0), cfg['orchard_spacing']):
                    add_tree('orchard_tree', x, y)
                plots.append(('orchard', p))
        elif t.get('landuse') == 'forest' or t.get('natural') == 'wood':
            for p in polys_of(g.intersection(win)):
                for x, y in grid_points(p.buffer(-1.0), cfg['forest_spacing'], rng, 1.0):
                    add_tree('forest_tree', x, y)
        elif t.get('landuse') == 'farmland':
            for p in polys_of(g.intersection(win)):
                plots.append(('farmland', p))
        elif t.get('natural') == 'tree' and isinstance(g, Point) and win.contains(g):
            add_tree('tree', g.x, g.y)
        elif t.get('natural') == 'tree_row' and isinstance(g, LineString):
            gi = g.intersection(win)
            for seg in getattr(gi, 'geoms', [gi]):
                if seg.length > 0:
                    for d0 in np.arange(0, seg.length, cfg['orchard_spacing']):
                        q = seg.interpolate(d0); add_tree('tree_row_tree', q.x, q.y)
        elif t.get('power') in ('tower', 'portal') and isinstance(g, Point) and win.contains(g):
            pt = cfg['power_tower']; h = min(zmax, pt['height'])
            top = pt['top_half'] + (pt['base_half'] - pt['top_half']) * (1 - h / pt['height'])
            add('power_tower', frustum(g.x, g.y, pt['base_half'], top, h, step),
                {'type': 'tower', 'x': r2(g.x), 'y': r2(g.y), 'b': pt['base_half'], 't': r2(top), 'h': r2(h)})
        elif t.get('power') == 'pole' and isinstance(g, Point) and win.contains(g):
            pp = cfg['power_pole']; h = min(zmax, pp['height'])
            add('power_pole', cylinder(g.x, g.y, pp['radius'], h, step),
                {'type': 'cylinder', 'x': r2(g.x), 'y': r2(g.y), 'r': pp['radius'], 'h': r2(h)})
        elif t.get('power') in ('line', 'minor_line') and isinstance(g, LineString) and g.intersects(win):
            if cfg['power_line_height'] > zmax:
                counts['power_line_above_zmax'] = counts.get('power_line_above_zmax', 0) + 1
        elif t.get('barrier') in ('wall', 'fence') and isinstance(g, LineString) and g.intersects(win):
            h = cfg['wall_height'] if t['barrier'] == 'wall' else cfg['fence_height']
            gi = g.intersection(win)
            for seg in getattr(gi, 'geoms', [gi]):
                if seg.length > 0:
                    ring = sample_line(list(seg.coords), step); zs = np.arange(0, h + 1e-9, step)
                    add('barrier_' + t['barrier'], np.column_stack([np.repeat(ring, len(zs), 0), np.tile(zs, len(ring))]),
                        {'type': 'wall', 'h': h, 'line': [[r2(x), r2(y)] for x, y in seg.coords]})

    cloud = np.vstack(clouds) if clouds else np.zeros((0, 3))
    keep = (np.abs(cloud[:, 0]) <= sx / 2) & (np.abs(cloud[:, 1]) <= sy / 2) & (cloud[:, 2] >= 0) & (cloud[:, 2] <= zmax)
    cloud = np.unique(np.round(cloud[keep] / (step / 2)) * (step / 2), axis=0).astype(np.float32)

    # free-space test at flight altitude and at start altitude
    tc = cfg['targets']; alt = cfg['flight_alt']
    band = cloud[np.abs(cloud[:, 2] - alt) <= 1.5][:, :2]
    kd = cKDTree(band) if len(band) else None

    from shapely.prepared import prep
    solid = [box(o['x'] - o['b'], o['y'] - o['b'], o['x'] + o['b'], o['y'] + o['b']) if o['type'] == 'tower'
             else Point(o['x'], o['y']).buffer(o['r']) if o['type'] == 'cylinder'
             else Polygon(o['poly']) if o['type'] == 'prism' else None for o in objects]
    solid = [g for g in solid if g is not None and not g.is_empty]
    solid_u = unary_union(solid) if solid else None
    solid_cache = {}

    def outside_solids(x, y, r):
        if solid_u is None:
            return True
        if r not in solid_cache:
            solid_cache[r] = prep(solid_u.buffer(r))
        return not solid_cache[r].contains(Point(x, y))

    def free(x, y, r, pts_kd=kd):
        return (pts_kd is None or not pts_kd.query_ball_point([x, y], r)) and outside_solids(x, y, r)

    def in_window(x, y, m=3.0):
        return abs(x) < sx / 2 - m and abs(y) < sy / 2 - m

    targets = []

    def add_target(x, y, kind):
        lon, lat = inv.transform(x, y)
        targets.append({'x': r2(x), 'y': r2(y), 'z': alt, 'plot': kind, 'lat': round(lat, 7), 'lon': round(lon, 7)})

    if tc.get('mode', 'plots') == 'plots':
        for kind, p in plots:
            if p.area < tc['min_plot_area']:
                continue
            inner = p.buffer(-tc['inset'])
            cands = grid_points(inner, tc['survey_spacing']) if not inner.is_empty else np.zeros((0, 2))
            if len(cands) == 0:
                rp = p.representative_point(); cands = np.array([[rp.x, rp.y]])
            if kind == 'orchard':   # survey above the gaps between trees, searched on a fine grid
                cands = grid_points(inner if not inner.is_empty else p, 1.0)
            for x, y in cands:
                if in_window(x, y) and free(x, y, tc['clearance']):
                    add_target(x, y, kind)
                    if kind == 'orchard':
                        break
    else:   # inspection: points on a ring offset from each structure, kept at least spacing apart
        chosen = []
        for p in inspect:
            ring = p.buffer(tc['offset'], join_style=2).exterior
            n = max(1, int(ring.length // tc['survey_spacing']))
            for k in range(n):
                q = ring.interpolate(k * ring.length / n)
                if in_window(q.x, q.y) and free(q.x, q.y, tc['clearance']) and \
                        all(math.hypot(q.x - cx, q.y - cy) >= tc['survey_spacing'] * 0.5 for cx, cy in chosen):
                    chosen.append((q.x, q.y)); add_target(q.x, q.y, 'inspection')

    gband = cloud[cloud[:, 2] <= 2.0][:, :2]
    gkd = cKDTree(gband) if len(gband) else None
    st = cfg['starts']; starts = []
    x0 = -sx / 2 + 5 if st['side'] == 'west' else sx / 2 - 5
    for yc in np.arange(-sy / 2 + 10, sy / 2 - 10, 1.0):
        ys = [yc + k * st['spacing'] for k in range(st['count'])]
        if all(free(x0, yy, st['clearance'], gkd) and free(x0, yy, st['clearance']) for yy in ys):
            starts = [{'x': x0, 'y': r2(yy), 'z': st['z']} for yy in ys]
            if abs(yc) < sy / 4:   # prefer a start group near the middle of the edge
                break
    od = os.path.join(a.out, cfg['name']); os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, 'map.pcd'), 'w', newline='\n') as f:
        f.write('# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n'
                f'COUNT 1 1 1\nWIDTH {len(cloud)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(cloud)}\nDATA ascii\n')
        np.savetxt(f, cloud, fmt='%.3f')
    res = cfg['grid_resolution']
    vox = (sx / res) * (sy / res) * ((zmax + 0.01) / res)
    scene = {'name': cfg['name'], 'map_size_x': sx, 'map_size_y': sy, 'map_size_z': zmax,
             'grid_resolution': res, 'virtual_ceil_height': round(zmax - 2 * res, 2), 'flight_alt': alt,
             'starts': starts, 'targets': targets}
    yaml.safe_dump(scene, open(os.path.join(od, 'scene.yaml'), 'w', newline='\n'), sort_keys=False, allow_unicode=True)
    json.dump({'name': cfg['name'], 'description': cfg.get('description', ''), 'size_x': sx, 'size_y': sy,
               'z_max': zmax, 'flight_alt': alt, 'attribution': 'Map data (c) OpenStreetMap contributors, ODbL',
               'plots': [{'kind': k, 'poly': [[r2(x), r2(y)] for x, y in p.exterior.coords[:-1]]} for k, p in plots],
               'objects': objects, 'starts': starts, 'targets': [{'x': t['x'], 'y': t['y'], 'z': t['z']} for t in targets]},
              open(os.path.join(od, 'objects.json'), 'w', newline='\n'), separators=(',', ':'))
    meta = {'source': 'OpenStreetMap', 'licence': 'ODbL 1.0, (c) OpenStreetMap contributors',
            'osm_file': os.path.basename(a.osm), 'center_lat': cfg['center_lat'], 'center_lon': cfg['center_lon'],
            'projection': 'transverse Mercator centred on the window, x east, y north, metres',
            'points': int(len(cloud)), 'objects': counts, 'plots_in_window': len(plots),
            'buildings_with_height_tag': n_bh_tag, 'targets': len(targets), 'target_mode': tc.get('mode', 'plots'),
            'starts': len(starts), 'grid_voxels_per_drone': int(vox),
            'grid_memory_per_drone_GB_estimate': round(vox * 15 / 1e9, 2),
            'assumptions': {k: cfg[k] for k in ('building_height_default', 'building_height_by_type', 'level_height',
                                                 'tree', 'orchard_spacing', 'forest_spacing', 'power_tower',
                                                 'power_pole', 'power_line_height', 'wall_height', 'fence_height')
                            if k in cfg} | ({'man_made': mm} if mm else {})}
    json.dump(meta, open(os.path.join(od, 'meta.json'), 'w'), indent=1, ensure_ascii=False)
    preview(cloud, plots, targets, starts, cfg, os.path.join(od, 'preview.png'))
    print(json.dumps({k: meta[k] for k in ('points', 'objects', 'plots_in_window', 'buildings_with_height_tag',
                                            'targets', 'starts', 'grid_memory_per_drone_GB_estimate')}, ensure_ascii=False))


def preview(cloud, plots, targets, starts, cfg, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 11})
    sx, sy = cfg['size_x'], cfg['size_y']
    fig, ax = plt.subplots(figsize=(8.5, 8.5 * sy / sx + 1.2))
    for kind, p in plots:
        ax.add_patch(MPoly(np.array(p.exterior.coords), closed=True, fc='#E8EDC9' if kind == 'farmland' else '#C9DDB4',
                           ec='#8C9A5B', lw=0.6, zorder=0))
    o = np.argsort(cloud[:, 2])
    sc = ax.scatter(cloud[o, 0], cloud[o, 1], c=cloud[o, 2], s=0.15, cmap='cividis', vmin=0, vmax=cfg['z_max'],
                    linewidths=0, zorder=1, rasterized=True)
    if targets:
        T = np.array([[t['x'], t['y']] for t in targets])
        ax.scatter(T[:, 0], T[:, 1], marker='o', s=22, facecolors='white', edgecolors='#D55E00', linewidths=1.2,
                   zorder=3, label=f'Target pool ({len(targets)})')
    if starts:
        S = np.array([[s['x'], s['y']] for s in starts])
        ax.scatter(S[:, 0], S[:, 1], marker='^', s=40, c='black', zorder=4, label='Drone starts')
    ax.set_xlim(-sx / 2, sx / 2); ax.set_ylim(-sy / 2, sy / 2); ax.set_aspect('equal')
    ax.set_xlabel('x (m, east)', fontsize=12); ax.set_ylabel('y (m, north)', fontsize=12)
    cb = fig.colorbar(sc, ax=ax, orientation='horizontal', fraction=0.05, pad=0.12)
    cb.set_label('Obstacle height (m)', fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False, fontsize=10)
    fig.text(0.99, 0.005, 'Map data (c) OpenStreetMap contributors, ODbL', ha='right', fontsize=7, color='#555555')
    fig.savefig(path, dpi=300, bbox_inches='tight'); plt.close(fig)


if __name__ == '__main__':
    main()
