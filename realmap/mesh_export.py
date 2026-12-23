#!/usr/bin/env python3
"""Export a realmap scene (objects.json from osm2scene.py) as 3D meshes for RViz and Gazebo.

Input   scenes/<name>/objects.json
Output  scenes/<name>/meshes/       buildings.stl, trees.stl, structures.stl, ground.stl, plots.stl
                                    (binary STL, metres, same local frame as map.pcd: x east, y north, z up,
                                    origin at the window centre; only the files that have content)
        gazebo/models/realmap_<name>/   model.config, model.sdf, meshes/*.stl  (static model, SDF 1.6)
        gazebo/worlds/realmap_<name>.world   world with sun, the model and nothing else

Usage
  python3 mesh_export.py scenes/factory_hitech
  python3 mesh_export.py scenes/farm_nonmuang
Requires numpy, shapely, trimesh, mapbox-earcut  (pip install trimesh mapbox-earcut)
"""
import json, math, os, shutil, sys
import numpy as np
import trimesh
from shapely.geometry import Polygon

COLORS = {   # RGBA 0..1, also used in the SDF materials and in the RViz markers
    'buildings': (0.62, 0.65, 0.67, 1.0), 'trees': (0.31, 0.56, 0.23, 1.0),
    'structures': (0.72, 0.75, 0.77, 1.0), 'ground': (0.36, 0.40, 0.36, 1.0), 'plots': (0.42, 0.52, 0.27, 1.0)}
COLLIDE = {'buildings', 'trees', 'structures', 'ground'}     # plots are visual only


def prism(poly, h):
    p = Polygon(poly)
    if not p.is_valid:
        p = p.buffer(0)
    parts = [p] if p.geom_type == 'Polygon' else list(p.geoms)
    return [trimesh.creation.extrude_polygon(q, h) for q in parts if q.area > 0.01]


def tree(o):
    crown = trimesh.creation.icosphere(subdivisions=1, radius=o['crown_r'])
    crown.apply_translation([o['x'], o['y'], o['crown_z']])
    th = max(0.1, o['crown_z'] - 0.6 * o['crown_r'])
    trunk = trimesh.creation.cylinder(radius=o['trunk_r'], height=th, sections=6)
    trunk.apply_translation([o['x'], o['y'], th / 2])
    return [crown, trunk]


def cylinder(o):
    m = trimesh.creation.cylinder(radius=o['r'], height=o['h'], sections=32)
    m.apply_translation([o['x'], o['y'], o['h'] / 2])
    return [m]


def tower(o):
    b, t, h, x, y = o['b'], o['t'], o['h'], o['x'], o['y']
    pts = [(x + sx * s, y + sy * s, z) for z, s in ((0, b), (h, t)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return [trimesh.convex.convex_hull(np.array(pts))]


def wall(o):
    out = []
    for (x0, y0), (x1, y1) in zip(o['line'][:-1], o['line'][1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.05:
            continue
        m = trimesh.creation.box(extents=[L, 0.25, o['h']])
        m.apply_transform(trimesh.transformations.rotation_matrix(math.atan2(y1 - y0, x1 - x0), [0, 0, 1]))
        m.apply_translation([(x0 + x1) / 2, (y0 + y1) / 2, o['h'] / 2])
        out.append(m)
    return out


def main():
    sd = sys.argv[1].rstrip('/')
    d = json.load(open(os.path.join(sd, 'objects.json')))
    name = d['name']
    groups = {k: [] for k in COLORS}
    for o in d['objects']:
        if o['type'] == 'prism':
            groups['buildings'] += prism(o['poly'], o['h'])
        elif o['type'] == 'tree':
            groups['trees'] += tree(o)
        elif o['type'] == 'cylinder':
            groups['structures'] += cylinder(o)
        elif o['type'] == 'tower':
            groups['structures'] += tower(o)
        elif o['type'] == 'wall':
            groups['structures'] += wall(o)
    g = trimesh.creation.box(extents=[d['size_x'], d['size_y'], 0.1]); g.apply_translation([0, 0, -0.05])
    groups['ground'] = [g]
    for p in d.get('plots', []):
        for m in prism(p['poly'], 0.03):
            m.apply_translation([0, 0, 0.005]); groups['plots'].append(m)

    md = os.path.join(sd, 'meshes'); os.makedirs(md, exist_ok=True)
    written, report = [], {}
    for k, ms in groups.items():
        path = os.path.join(md, f'{k}.stl')
        if not ms:
            if os.path.exists(path):
                os.remove(path)
            continue
        m = trimesh.util.concatenate(ms)
        m.export(path)
        written.append(k)
        report[k] = {'parts': len(ms), 'faces': int(len(m.faces)), 'bounds': np.round(m.bounds, 2).tolist()}

    # Gazebo model + world (SDF 1.6 reads in Gazebo Classic 11 and in Gazebo Fortress)
    root = os.path.normpath(os.path.join(sd, '..', '..', 'gazebo'))
    mname = f'realmap_{name}'
    mdir = os.path.join(root, 'models', mname)
    if os.path.isdir(mdir):
        shutil.rmtree(mdir)
    os.makedirs(os.path.join(mdir, 'meshes'))
    links = []
    for k in written:
        shutil.copy(os.path.join(md, f'{k}.stl'), os.path.join(mdir, 'meshes', f'{k}.stl'))
        r, gg, b, a = COLORS[k]
        geom = f'<geometry><mesh><uri>model://{mname}/meshes/{k}.stl</uri></mesh></geometry>'
        col = f'\n        <collision name="{k}_collision">{geom}</collision>' if k in COLLIDE else ''
        links.append(f'''      <visual name="{k}_visual">
        {geom}
        <material><ambient>{r} {gg} {b} {a}</ambient><diffuse>{r} {gg} {b} {a}</diffuse></material>
      </visual>{col}''')
    open(os.path.join(mdir, 'model.sdf'), 'w').write(f'''<?xml version="1.0"?>
<!-- {d.get('description', name)}. {d['attribution']}. Generated by mesh_export.py from objects.json. -->
<sdf version="1.6">
  <model name="{mname}">
    <static>true</static>
    <link name="scene">
{chr(10).join(links)}
    </link>
  </model>
</sdf>
''')
    open(os.path.join(mdir, 'model.config'), 'w').write(f'''<?xml version="1.0"?>
<model>
  <name>{mname}</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>{d.get('description', name)}. Local frame x east, y north, z up, metres. {d['attribution']}.</description>
</model>
''')
    os.makedirs(os.path.join(root, 'worlds'), exist_ok=True)
    open(os.path.join(root, 'worlds', f'{mname}.world'), 'w').write(f'''<?xml version="1.0"?>
<sdf version="1.6">
  <world name="{mname}">
    <gravity>0 0 -9.81</gravity>
    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.75 0.85 0.95 1</background><shadows>true</shadows></scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 100 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse><specular>0.2 0.2 0.2 1</specular>
      <direction>0.4 0.6 -1</direction>
    </light>
    <include>
      <uri>model://{mname}</uri>
      <pose>0 0 0 0 0 0</pose>
    </include>
  </world>
</sdf>
''')
    print(json.dumps({'scene': name, 'meshes': report, 'gazebo_model': mdir,
                      'world': os.path.join(root, 'worlds', f'{mname}.world')}, indent=1))


if __name__ == '__main__':
    main()
