import copy
import os
import random
import sys

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_plan  # noqa: E402

SCENES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scenes')
LLM = {'slug': 'modelx', 'model': 'vendor/modelx', 'prompt_variant': 'P0', 'temperature': 0.0,
       'provider': None, 'reasoning': None, 'max_tokens': 1024, 'extra': 'dropped'}


def load_scene(name):
    with open(os.path.join(SCENES_DIR, name, 'scene.yaml')) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def factory():
    return load_scene('factory_hitech')


@pytest.fixture(scope='module')
def farm():
    return load_scene('farm_nonmuang')


def test_seeds():
    assert list(exp_plan.SEEDS['factory_hitech']) == list(range(301, 311))
    assert list(exp_plan.SEEDS['farm_nonmuang']) == list(range(311, 321))


def test_nested_prefix(factory, farm):
    for scene in (factory, farm):
        for seed in (301, 305, 316):
            t5 = exp_plan.targets_nested(scene, seed, 5)
            t10 = exp_plan.targets_nested(scene, seed, 10)
            t15 = exp_plan.targets_nested(scene, seed, 15)
            assert (len(t5), len(t10), len(t15)) == (5, 10, 15)
            assert t10[:5] == t5
            assert t15[:10] == t10
            assert [t['id'] for t in t15] == list(range(15))
            assert all(t['priority'] == 0 for t in t15)
            expect = random.Random(seed).sample(scene['targets'], 15)
            assert [(t['x'], t['y']) for t in t15] == [
                (round(float(e['x']), 3), round(float(e['y']), 3)) for e in expect]


def test_event_window_and_caps():
    for seed in range(301, 321):
        ev = exp_plan.rm_event(seed)
        assert ev['type'] == 'S4_range_limits'
        assert 5.0 <= ev['t'] <= 20.0
        assert ev['k'] in (1, 2)
        assert len(ev['limits']) == ev['k']
        ids = [lim['drone_id'] for lim in ev['limits']]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)
        for lim in ev['limits']:
            assert 133.333 <= lim['range_limit'] <= 200.0


def test_event_seed_311():
    ev = exp_plan.rm_event(311)
    rng = random.Random(311 * 1009 + 4)
    t = rng.uniform(5, 20)
    k = rng.choice((1, 2))
    drones = sorted(rng.sample(range(3), k))
    caps = [round(rng.uniform(10, 15) * 400 / 30, 3) for _ in drones]
    assert ev['t'] == pytest.approx(20.0, abs=0.05)
    assert ev['t'] == round(t, 3)
    assert ev['k'] == k
    assert [lim['drone_id'] for lim in ev['limits']] == drones
    assert [lim['range_limit'] for lim in ev['limits']] == caps


def test_same_event_all_levels_and_conditions(factory):
    seed = 303
    plans = [exp_plan.build_plan(factory, 'factory_hitech', n, seed, c, LLM if c in ('Proposed', 'B2') else None)
             for n in (5, 10, 15) for c in ('B1', 'B1r', 'Proposed', 'B2')]
    assert all(p['events'] == plans[0]['events'] for p in plans)
    assert plans[0]['events'] == [exp_plan.rm_event(seed)]


def test_run_ids(factory):
    b1 = exp_plan.build_plan(factory, 'factory_hitech', 10, 301, 'B1')
    b1r = exp_plan.build_plan(factory, 'factory_hitech', 10, 301, 'B1r')
    pr = exp_plan.build_plan(factory, 'factory_hitech', 15, 302, 'Proposed', LLM)
    b2 = exp_plan.build_plan(factory, 'factory_hitech', 5, 303, 'B2', LLM)
    assert b1['run_id'] == 'B1_RM6_factory_hitech_T10_s301'
    assert b1r['run_id'] == 'B1r_RM6_factory_hitech_T10_s301'
    assert pr['run_id'] == 'Proposed_RM6_factory_hitech_T15_s302__modelx'
    assert b2['run_id'] == 'B2_RM6_factory_hitech_T5_s303__modelx'


def test_plan_constants(factory, farm):
    p = exp_plan.build_plan(farm, 'farm_nonmuang', 5, 311, 'Proposed', LLM)
    assert p['scenario'] == 'RM6_farm_nonmuang_T5'
    assert p['scene'] == 'farm_nonmuang'
    assert p['seed'] == 311
    assert p['condition'] == 'Proposed'
    assert p['num_drones'] == 3
    assert p['reach_threshold'] == 0.5
    assert p['max_range'] == 666.7
    assert p['goal_z'] == float(farm['flight_alt'])
    assert p['goal_frame'] == 'world'
    hx, hy = float(farm['map_size_x']) / 2, float(farm['map_size_y']) / 2
    assert p['field_bounds'] == {'x_min': -hx, 'x_max': hx, 'y_min': -hy, 'y_max': hy}
    assert p['run_control'] == {'settle_seconds': 3.0, 'max_run_seconds': 1800.0,
                                'odom_timeout_seconds': 30.0}
    assert set(p['llm']) == set(exp_plan.LLM_KEYS)
    assert p['llm']['slug'] == 'modelx' and p['llm']['prompt_variant'] == 'P0'
    assert 'llm' not in exp_plan.build_plan(farm, 'farm_nonmuang', 5, 311, 'B1')
    for key in ('run_id', 'targets', 'events'):
        assert key in p


def test_errors(factory):
    with pytest.raises(ValueError):
        exp_plan.build_plan(factory, 'factory_hitech', 5, 301, 'Proposed')
    with pytest.raises(ValueError):
        exp_plan.build_plan(factory, 'factory_hitech', 5, 301, 'B3')


def test_b1r_plan_equals_b1_except_run_id(factory):
    b1 = exp_plan.build_plan(factory, 'factory_hitech', 15, 302, 'B1')
    b1r = exp_plan.build_plan(factory, 'factory_hitech', 15, 302, 'B1r')
    assert b1r['condition'] == 'B1'
    assert b1r['rerun'] is True
    assert 'rerun' not in b1
    x, y = copy.deepcopy(b1), copy.deepcopy(b1r)
    for d in (x, y):
        d.pop('run_id')
        d.pop('rerun', None)
    assert x == y
