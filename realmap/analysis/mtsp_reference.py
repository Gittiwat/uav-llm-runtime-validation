#!/usr/bin/env python3
"""mTSP reference: minimum total travel distance of 3 drones that start at their own start points,
visit every target once and end anywhere (open paths: each route ends at a zero-cost dummy depot).
Distances are the relay's A* path lengths (global_path.plan_path) on the scene grid. Descriptive
reference for the per-plan total path, no event. OR-Tools routing, integer centimetres.

Usage
  python3 mtsp_reference.py --out <dir> [--levels 5,10,15] [--time-limit 30] [--workers N]
"""
import argparse
import csv
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import offline_sensitivity as O  # noqa: E402

UNREACHABLE_CM = 10 ** 8      # cost of a pair the relay cannot connect (1,000 km), flagged in the output
STATUS_NAMES = {0: 'ROUTING_NOT_SOLVED', 1: 'ROUTING_SUCCESS', 2: 'ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED',
                3: 'ROUTING_FAIL', 4: 'ROUTING_FAIL_TIMEOUT', 5: 'ROUTING_INVALID', 6: 'ROUTING_INFEASIBLE',
                7: 'ROUTING_OPTIMAL'}


def solve_open_mtsp(D, n_vehicles=3, time_limit_s=30):
    """D: integer matrix over n_vehicles start nodes (0..n_vehicles-1) then the targets. Returns
    (min total cost, status name); cost None when no solution. A dummy depot with zero cost is the
    common end node, so every route is an open path."""
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    n = len(D)
    depot = n
    mgr = pywrapcp.RoutingIndexManager(n + 1, n_vehicles, list(range(n_vehicles)), [depot] * n_vehicles)
    routing = pywrapcp.RoutingModel(mgr)

    def cost(i, j):
        a, b = mgr.IndexToNode(i), mgr.IndexToNode(j)
        return 0 if b == depot or a == depot else int(D[a][b])
    cb = routing.RegisterTransitCallback(cost)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(int(time_limit_s))
    sol = routing.SolveWithParameters(p)
    status = STATUS_NAMES.get(routing.status(), str(routing.status()))
    if sol is None:
        return None, status
    return sol.ObjectiveValue(), status


def solve_plan(objects, scene, targets, time_limit_s=30, workers=None, res=O.RELAY_RES, margin=O.RELAY_MARGIN):
    """mTSP reference for one plan: relay A* distances among the starts and targets of `scene`."""
    starts = [(float(s['x']), float(s['y'])) for s in scene['starts']]
    pts = starts + [(float(t['x']), float(t['y'])) for t in targets]
    n = len(pts)
    idx = [(i, j) for i in range(n) for j in range(i + 1, n) if not (i < len(starts) and j < len(starts))]
    mets = O.pair_metrics(objects, scene['map_size_x'], scene['map_size_y'], [(pts[i], pts[j]) for i, j in idx],
                          res=res, margin=margin, workers=workers)
    D = [[0] * n for _ in range(n)]
    n_unreach = 0
    for (i, j), m in zip(idx, mets):
        c = int(round(m['path_m'] * 100)) if m['found'] else UNREACHABLE_CM
        n_unreach += int(not m['found'])
        D[i][j] = D[j][i] = c
    total, status = solve_open_mtsp(D, len(starts), time_limit_s)
    return {'mtsp_total_m': float('nan') if total is None else total / 100.0, 'status': status,
            'n_unreachable': n_unreach}


def main(argv=None):
    import json
    import exp_plan as E
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--levels', default='5,10,15')
    ap.add_argument('--scenes', default='factory_hitech,farm_nonmuang')
    ap.add_argument('--time-limit', type=int, default=30)
    ap.add_argument('--workers', type=int, default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for sc in a.scenes.split(','):
        d = os.path.join(O.REALMAP, 'scenes', sc)
        scene = yaml.safe_load(open(os.path.join(d, 'scene.yaml')))
        objects = json.load(open(os.path.join(d, 'objects.json')))['objects']
        for seed in E.SEEDS[sc]:
            for n in [int(x) for x in a.levels.split(',')]:
                r = solve_plan(objects, scene, E.targets_nested(scene, seed, n), a.time_limit, a.workers)
                rows.append([sc, seed, n, f"{r['mtsp_total_m']:.2f}", r['status'], r['n_unreachable']])
                print(rows[-1], flush=True)
    with open(os.path.join(a.out, 'mtsp_reference.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scene', 'seed', 'n', 'mtsp_total_m', 'status', 'n_unreachable_pairs'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
