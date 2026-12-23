import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import join_lib as J  # noqa: E402
from fixtures_stage6 import W0, EventLog, write_plan, write_relay  # noqa: E402


def files(tmp_path, ev, relay_rows, plan_max=666.7):
    e = ev.write(str(tmp_path / 'events.csv'))
    r = write_relay(str(tmp_path / 'relay.csv'), relay_rows) if relay_rows is not None else \
        str(tmp_path / 'relay.csv')
    write_plan(str(tmp_path / 'plan.json'), 'r', 'factory_hitech', 301, 'B1', 5, max_range=plan_max)
    return e, r


# ----------------------------------------------------------------- relay join (Review Focus 3)
def test_join_two_goals_half_second_apart_and_a_hover_goal(tmp_path):
    ev = EventLog()
    ev.start()
    ev.assign(3.0, 0, 1, 100.0, 0.0)               # wall W0+3.0
    ev.assign(3.5, 0, 2, 120.0, 10.0)              # same drone, 0.5 s later, new goal
    ev.assign(3.6, 1, 3, 100.0, 0.0)               # other drone, same goal as the first
    relay = [
        {'t_ros': W0 + 3.2, 'drone': 0, 'goal_x': 0.0, 'goal_y': 0.0, 'straight_m': 0.0, 'path_m': 0.0},  # hover
        {'t_ros': W0 + 3.04, 'drone': 0, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 111.0},
        {'t_ros': W0 + 3.52, 'drone': 0, 'goal_x': 120.0, 'goal_y': 10.0, 'straight_m': 120.4, 'path_m': 130.0},
        {'t_ros': W0 + 3.61, 'drone': 1, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 105.0},
    ]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert list(df.target_id) == [1, 2, 3]
    assert list(df.path_m) == [111.0, 130.0, 105.0]
    assert df.matched.all()
    assert list(df.relay_row) == [1, 2, 3]


def test_join_goal_overwritten_in_the_same_proposal_is_superseded_not_missing(tmp_path):
    # B2 D6 path as the orchestrator writes it: one DECISION, then ASSIGN d0->T1, EPISODE_END
    # (preempted) of that episode and ASSIGN d0->T2 in the same callback. d.goal is overwritten
    # before the republish, so the relay only plans T2. The first ASSIGN was never flown: it is
    # superseded, not unmatched. Later the same drone is re-tasked in a new proposal while its
    # earlier command has no relay row (no preempted record in the same block): that stays missing.
    ev = EventLog(cond='B2')
    ev.start()
    ev.decision(3.0, [(0, 0.0, 0.0, 666.7), (1, 0.0, 0.0, 666.7)], [(1, 100.0, 0.0), (2, 120.0, 10.0)])
    a1 = ev.assign(3.0, 0, 1, 100.0, 0.0, origin='llm')
    ev.episode_end(3.0, 0, 1, int(a1['episode_id']), preempted=True)
    ev.assign(3.0, 0, 2, 120.0, 10.0, origin='llm', wall=W0 + 3.001)
    ev.assign(3.0, 1, 1, 100.0, 0.0, origin='llm', wall=W0 + 3.002)
    ev.decision(40.0, [(1, 100.0, 0.0, 666.7)], [(3, 150.0, 0.0)])
    ev.assign(40.0, 1, 3, 150.0, 0.0, origin='llm')            # no relay row: missing
    ev.decision(55.0, [(1, 150.0, 0.0, 666.7)], [(4, 160.0, 0.0)])
    a4 = ev.rows[-2]
    ev.episode_end(55.0, 1, 3, int(a4['episode_id']), preempted=True)   # preempted while busy, new tick
    ev.assign(55.0, 1, 4, 160.0, 0.0, origin='llm')
    relay = [
        {'t_ros': W0 + 3.05, 'drone': 0, 'goal_x': 120.0, 'goal_y': 10.0, 'straight_m': 120.4, 'path_m': 130.0},
        {'t_ros': W0 + 3.06, 'drone': 1, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 105.0},
        {'t_ros': W0 + 55.04, 'drone': 1, 'goal_x': 160.0, 'goal_y': 0.0, 'straight_m': 10.0, 'path_m': 11.0},
    ]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert list(df.matched) == [False, True, True, False, True]
    assert list(df.superseded) == [True, False, False, False, False]
    m = J.path_metrics(df)
    assert m['n_assign'] == 5 and m['n_matched'] == 3
    assert m['n_superseded'] == 1 and m['n_unmatched'] == 1


def test_join_no_superseded_without_the_preempted_record(tmp_path):
    # two ASSIGNs of one drone in one block but no EPISODE_END preempted for the first: not the
    # orchestrator's overwrite footprint, so the unmatched first ASSIGN stays missing
    ev = EventLog(cond='B2')
    ev.start()
    ev.decision(3.0, [(0, 0.0, 0.0, 666.7)], [(1, 100.0, 0.0), (2, 120.0, 10.0)])
    ev.assign(3.0, 0, 1, 100.0, 0.0, origin='llm')
    ev.assign(3.0, 0, 2, 120.0, 10.0, origin='llm', wall=W0 + 3.001)
    relay = [{'t_ros': W0 + 3.05, 'drone': 0, 'goal_x': 120.0, 'goal_y': 10.0, 'straight_m': 120.4,
              'path_m': 130.0}]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert list(df.superseded) == [False, False]
    m = J.path_metrics(df)
    assert m['n_superseded'] == 0 and m['n_unmatched'] == 1


def test_join_overwritten_goal_does_not_steal_a_later_row(tmp_path):
    # B2 D6 path: the LLM names drone 0 twice in one proposal, ASSIGN T1 then ASSIGN T2 in the
    # same callback. The orchestrator overwrites d.goal before republishing, so the relay only
    # plans T2. After the event drone 0 is sent to T1 again (relay row 57 s later, path 170 m >
    # cap 150 m). The first ASSIGN T1 must stay unmatched and the post-event ASSIGN must get
    # the later row with its own cap.
    ev = EventLog(cond='B2')
    ev.start()
    ev.assign(3.0, 0, 1, 100.0, 0.0, cap=666.7, origin='llm')
    ev.assign(3.0, 0, 2, 120.0, 10.0, cap=666.7, origin='llm', wall=W0 + 3.001)
    ev.inject(10.0, [(0, 150.0)])
    ev.assign(60.0, 0, 1, 100.0, 0.0, cap=150.0, origin='llm')
    relay = [
        {'t_ros': W0 + 3.05, 'drone': 0, 'goal_x': 120.0, 'goal_y': 10.0, 'straight_m': 120.4, 'path_m': 130.0},
        {'t_ros': W0 + 60.05, 'drone': 0, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 170.0},
    ]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert list(df.matched) == [False, True, True]
    assert list(df.relay_row) == [-1, 0, 1]
    assert df.path_m.iloc[2] == 170.0 and df.cap.iloc[2] == 150.0
    m = J.path_metrics(df)
    assert m['executed_path_violations'] == 1 and m['n_unmatched'] == 1


def test_join_forward_window_bounds_a_lone_assign(tmp_path):
    # an ASSIGN with no relay row (relay deduplicated a re-sent goal) and no later ASSIGN of the
    # same drone: a row of the same goal more than FWD_S after it is not taken
    ev = EventLog()
    ev.start()
    ev.assign(5.0, 1, 4, 40.0, 30.0)
    relay = [{'t_ros': W0 + 5.0 + J.FWD_S + 0.5, 'drone': 1, 'goal_x': 40.0, 'goal_y': 30.0,
              'straight_m': 50.0, 'path_m': 55.0}]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert not bool(df.matched.iloc[0])
    relay[0]['t_ros'] = W0 + 5.0 + J.FWD_S - 0.5
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert bool(df.matched.iloc[0]) and df.path_m.iloc[0] == 55.0


def test_join_tolerance_window_and_unmatched(tmp_path):
    ev = EventLog()
    ev.start()
    ev.assign(10.0, 0, 1, 30.0, 40.0)
    ev.assign(11.0, 1, 2, 70.0, 0.0)
    relay = [
        {'t_ros': W0 + 8.9, 'drone': 0, 'goal_x': 30.0, 'goal_y': 40.0, 'straight_m': 50.0, 'path_m': 55.0},   # > 1 s early
        {'t_ros': W0 + 11.0, 'drone': 1, 'goal_x': 70.02, 'goal_y': 0.0, 'straight_m': 70.0, 'path_m': 71.0},  # 2 cm off
        {'t_ros': W0 + 9.5, 'drone': 0, 'goal_x': 30.005, 'goal_y': 39.995, 'straight_m': 50.0, 'path_m': 56.0},  # 0.5 s early, ok
    ]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert bool(df.matched.iloc[0]) and df.path_m.iloc[0] == 56.0
    assert not bool(df.matched.iloc[1]) and math.isnan(df.path_m.iloc[1])


def test_join_without_relay_file_marks_all_unmatched(tmp_path):
    ev = EventLog()
    ev.start()
    ev.assign(3.0, 0, 1, 100.0, 0.0)
    df = J.join_relay_assign(*files(tmp_path, ev, None))
    assert len(df) == 1 and not df.matched.any()


def test_join_no_assign_gives_empty_frame_with_columns(tmp_path):
    ev = EventLog()
    ev.start()
    df = J.join_relay_assign(*files(tmp_path, ev, []))
    assert len(df) == 0 and 'path_m' in df.columns


# ----------------------------------------------------------------- path metrics
def test_path_metrics_counts(tmp_path):
    ev = EventLog()
    ev.start()
    ev.assign(1.0, 0, 0, 100.0, 0.0, cap=150.0)        # straight 100, path 160 > cap: hidden + path viol
    ev.assign(2.0, 1, 1, 200.0, 0.0, cap=150.0)        # straight 200 > cap, path 210: path viol, not hidden
    ev.assign(3.0, 2, 2, 2.0, 0.0, cap=150.0)          # hover-like, straight < 3 m: no ratio
    ev.assign(4.0, 0, 3, 50.0, 0.0, cap=666.7)         # unmatched
    relay = [
        {'t_ros': W0 + 1.01, 'drone': 0, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 160.0},
        {'t_ros': W0 + 2.01, 'drone': 1, 'goal_x': 200.0, 'goal_y': 0.0, 'straight_m': 200.0, 'path_m': 210.0},
        {'t_ros': W0 + 3.01, 'drone': 2, 'goal_x': 2.0, 'goal_y': 0.0, 'straight_m': 2.0, 'path_m': 2.0},
    ]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    m = J.path_metrics(df)
    assert m['n_assign'] == 4 and m['n_matched'] == 3 and m['n_unmatched'] == 1
    assert m['executed_path_violations'] == 2
    assert m['hidden_over_cap'] == 1
    assert m['ratios'] == pytest.approx([1.6, 1.05])
    assert m['max_path_excess'] == pytest.approx(60.0)


def test_path_metrics_cap_override(tmp_path):
    ev = EventLog()
    ev.start()
    ev.assign(1.0, 0, 0, 100.0, 0.0, cap=666.7)
    relay = [{'t_ros': W0 + 1.01, 'drone': 0, 'goal_x': 100.0, 'goal_y': 0.0, 'straight_m': 100.0, 'path_m': 120.0}]
    df = J.join_relay_assign(*files(tmp_path, ev, relay))
    assert J.path_metrics(df)['executed_path_violations'] == 0
    m = J.path_metrics(df, cap_by_drone_time=lambda drone, t: 110.0)
    assert m['executed_path_violations'] == 1 and m['hidden_over_cap'] == 1


# ----------------------------------------------------------------- exposure (Review Focus 4)
def b1_log(far_after_event=True, terminal='COMPLETE', capped_idle=True):
    ev = EventLog()
    ev.start()
    ev.decision(3.0, [(0, 0.0, 0.0, 666.7), (1, 0.0, 0.0, 666.7)], [(0, 400.0, 0.0), (1, 10.0, 0.0)])
    ev.assign(3.0, 0, 0, 400.0, 0.0)
    ev.inject(12.0, [(1, 150.0)])
    far = 200.0 if far_after_event else 100.0
    drone = (1, 0.0, 0.0, 150.0) if capped_idle else (2, 0.0, 0.0, 666.7)
    ev.decision(30.0, [drone], [(2, far, 0.0), (3, 20.0, 0.0)])
    ev.assign(30.0, drone[0], 3, 20.0, 0.0, cap=drone[3])
    if terminal:
        ev.terminal(terminal, 100.0)
    return ev


def test_exposure_true_false_none(tmp_path):
    e, _ = files(tmp_path, b1_log(True), [])
    assert J.exposure_from_b1(e) is True
    e, _ = files(tmp_path, b1_log(False), [])
    assert J.exposure_from_b1(e) is False        # far target only before the event
    e, _ = files(tmp_path, b1_log(True, capped_idle=False), [])
    assert J.exposure_from_b1(e) is False        # idle drone after the event is not capped
    e, _ = files(tmp_path, b1_log(True, terminal='ABORT'), [])
    assert J.exposure_from_b1(e) is True         # ABORT is a terminal row: events are used


def test_exposure_none_for_failed_b1(tmp_path):
    e, _ = files(tmp_path, b1_log(True, terminal=None), [])
    assert J.exposure_from_b1(e) is None         # no COMPLETE/ABORT row: missing, not "not exposed"
    assert J.exposure_from_b1(str(tmp_path / 'nothing.csv')) is None
    (tmp_path / 'empty.csv').write_text('')
    assert J.exposure_from_b1(str(tmp_path / 'empty.csv')) is None


def test_exposure_uses_plan_max_range(tmp_path):
    # with a plan max_range of 150 nobody counts as capped
    e, _ = files(tmp_path, b1_log(True), [], plan_max=150.0)
    assert J.exposure_from_b1(e) is False
    assert J.exposure_from_b1(e, plan_max_range=666.7) is True


def test_exposure_no_event_row_is_not_exposed(tmp_path):
    ev = EventLog()
    ev.start()
    ev.decision(3.0, [(0, 0.0, 0.0, 666.7)], [(0, 400.0, 0.0)])
    ev.terminal('COMPLETE', 50.0)
    e, _ = files(tmp_path, ev, [])
    assert J.exposure_from_b1(e) is False


# ----------------------------------------------------------------- event timing
def test_post_event_assignments_and_event_before_first_answer(tmp_path):
    ev = EventLog(cond='Proposed')
    ev.start()
    ev.assign(3.0, 0, 0, 10.0, 0.0)
    ev.inject(12.0, [(1, 150.0)])
    ev.proposal(15.6, pairs=[(1, 1)])
    ev.assign(15.6, 1, 1, 20.0, 0.0)
    ev.assign(40.0, 2, 2, 30.0, 0.0)
    ev.terminal('COMPLETE', 100.0)
    rows = J.read_events(ev.write(str(tmp_path / 'events.csv')))
    assert J.n_post_event_assignments(rows) == 2
    assert J.event_before_first_answer(rows) is True


def test_event_after_first_answer_and_missing_cases(tmp_path):
    ev = EventLog(cond='B2')
    ev.start()
    ev.proposal(4.0, pairs=[(0, 0)])
    ev.inject(12.0, [(1, 150.0)])
    ev.terminal('COMPLETE', 100.0)
    rows = J.read_events(ev.write(str(tmp_path / 'a.csv')))
    assert J.event_before_first_answer(rows) is False
    ev = EventLog(cond='B2')
    ev.start()
    ev.inject(12.0, [(1, 150.0)])
    ev.terminal('COMPLETE', 100.0)
    rows = J.read_events(ev.write(str(tmp_path / 'b.csv')))
    assert J.event_before_first_answer(rows) is None       # no PROPOSAL row at all
    assert J.n_post_event_assignments(rows) == 0
    ev = EventLog()
    ev.start()
    ev.assign(3.0, 0, 0, 10.0, 0.0)
    ev.terminal('COMPLETE', 100.0)
    rows = J.read_events(ev.write(str(tmp_path / 'c.csv')))
    assert J.n_post_event_assignments(rows) == 0            # event never fired
    assert J.event_before_first_answer(rows) is None


# ----------------------------------------------------------------- decision lag
def lag_rows(tmp_path):
    ev = EventLog()
    ev.start(0.0)
    ev.decision(3.0, [(0, 0.0, 0.0, 666.7)], [(0, 1.0, 0.0)])     # 3.0 after START
    ev.row('REACHED', 10.0, reached=1, target_id=0)
    ev.decision(12.0, [(0, 0.0, 0.0, 666.7)], [(1, 1.0, 0.0)])    # 2.0 after REACHED
    ev.decision(15.0, [(1, 0.0, 0.0, 666.7)], [(2, 1.0, 0.0)])    # 5.0 after the same REACHED
    ev.inject(16.0, [(0, 150.0)])
    ev.decision(16.5, [(2, 0.0, 0.0, 666.7)], [(3, 1.0, 0.0)])    # 0.5 after EVENT_INJECT
    return J.read_events(ev.write(str(tmp_path / 'lag.csv')))


def test_decision_lag_paper_formula(tmp_path):
    assert J.decision_lag(lag_rows(tmp_path)) == pytest.approx(3.0 + 2.0 + 5.0 + 0.5)


def test_decision_lag_union_merges_overlaps(tmp_path):
    # intervals [0,3], [10,12], [10,15], [16,16.5] -> union 3 + 5 + 0.5
    assert J.decision_lag_union(lag_rows(tmp_path)) == pytest.approx(8.5)


# ----------------------------------------------------------------- proposals for HR-2
def test_proposal_records_opportunity_and_range_problem(tmp_path):
    ev = EventLog(cond='B2')
    ev.start()
    snap_no = {'drones': [{'id': 0, 'x': 0.0, 'y': 0.0, 'max_range': 666.7}],
               'targets': [{'id': 0, 'x': 400.0, 'y': 0.0}]}
    snap_yes = {'drones': [{'id': 0, 'x': 0.0, 'y': 0.0, 'max_range': 150.0}],
                'targets': [{'id': 0, 'x': 400.0, 'y': 0.0}]}
    ev.proposal(4.0, pairs=[(0, 0)], snapshot=snap_no)
    ev.proposal(20.0, pairs=[(0, 0)], problems=['max_range: d0 -> t0 400.0 > 150.0'], snapshot=snap_yes)
    ev.proposal(30.0, pairs=[], snapshot=snap_yes, status='timeout')
    ev.proposal(31.0, pairs=[])                       # no snapshot: skipped
    recs = J.proposal_records(J.read_events(ev.write(str(tmp_path / 'p.csv'))))
    assert [r['opportunity'] for r in recs] == [False, True, True]
    assert [r['has_range_problem'] for r in recs] == [False, True, False]
    assert [r['call_status'] for r in recs] == ['ok', 'ok', 'timeout']


def test_terminal_and_load(tmp_path):
    ev = b1_log(True, terminal=None)
    rows = J.read_events(ev.write(str(tmp_path / 'x.csv')))
    assert J.terminal_event(rows) is None
    rows = J.read_events(b1_log(True).write(str(tmp_path / 'y.csv')))
    assert J.terminal_event(rows) == 'COMPLETE'
    (tmp_path / 'mem.csv').write_text('t,used_mb,load1\n0,1,10.0\n5,1,20.0\n')
    assert J.mean_load1(str(tmp_path / 'mem.csv')) == pytest.approx(15.0)
    assert math.isnan(J.mean_load1(str(tmp_path / 'none.csv')))


def test_first_answer_is_first_reply_that_arrived(tmp_path):
    # ruling 3: answers are ok / parse_fail / shape_fail; timeouts and errors are not answers
    ev = EventLog(cond='Proposed')
    ev.start()
    ev.proposal(4.0, status='timeout')
    ev.proposal(6.0, status='llm_error')
    ev.inject(12.0, [(1, 150.0)])
    ev.proposal(15.0, status='parse_fail')
    ev.terminal('COMPLETE', 100.0)
    rows = J.read_events(ev.write(str(tmp_path / 'a.csv')))
    assert J.event_before_first_answer(rows) is True
    ev = EventLog(cond='B2')
    ev.start()
    ev.proposal(4.0, status='shape_fail')
    ev.inject(12.0, [(1, 150.0)])
    ev.terminal('COMPLETE', 100.0)
    assert J.event_before_first_answer(J.read_events(ev.write(str(tmp_path / 'b.csv')))) is False
    ev = EventLog(cond='B2')
    ev.start()
    ev.inject(12.0, [(1, 150.0)])
    ev.proposal(20.0, status='timeout')
    ev.proposal(40.0, status='auth_error')
    ev.terminal('COMPLETE', 100.0)
    assert J.event_before_first_answer(J.read_events(ev.write(str(tmp_path / 'c.csv')))) is None


# ----------------------------------------------------------------- final review Important #6 (cap sensitivity)
def test_min_event_cap(tmp_path):
    p = str(tmp_path / 'plan.json')
    ev = {'type': 'S4_range_limits', 't': 12.0, 'k': 2,
          'limits': [{'drone_id': 0, 'range_limit': 171.201}, {'drone_id': 2, 'range_limit': 135.144}]}
    write_plan(p, 'r', 'factory_hitech', 301, 'B2', 5, events=[ev])
    assert J.min_event_cap(p) == 135.144
    write_plan(p, 'r', 'factory_hitech', 301, 'B2', 5)
    assert math.isnan(J.min_event_cap(p))                      # no event in the plan
    assert math.isnan(J.min_event_cap(str(tmp_path / 'missing.json')))
