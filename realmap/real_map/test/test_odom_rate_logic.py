import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from real_map.odom_rate_logic import CSV_COLS, OdomRateCounter, open_rate_log  # noqa: E402


def test_hz_is_count_over_period():
    c = OdomRateCounter(3, 5.0)
    for _ in range(150):
        c.on_msg(0)
    for _ in range(50):
        c.on_msg(2)
    rows = c.rows(100.0)
    assert rows == [[100.0, 0, 30.0], [100.0, 1, 0.0], [100.0, 2, 10.0]]


def test_counts_reset_after_rows():
    c = OdomRateCounter(2, 2.0)
    c.on_msg(1)
    c.on_msg(1)
    c.rows(1.0)
    assert c.rows(3.0) == [[3.0, 0, 0.0], [3.0, 1, 0.0]]


def test_zero_rows_never_skipped():
    rows = OdomRateCounter(3, 5.0).rows(7.5)
    assert [r[1] for r in rows] == [0, 1, 2]
    assert all(r[2] == 0.0 for r in rows)


def test_unknown_drone_ignored():
    c = OdomRateCounter(2, 1.0)
    c.on_msg(5)
    assert [r[2] for r in c.rows(0.0)] == [0.0, 0.0]


def test_open_rate_log_creates_folder_and_header_once(tmp_path):
    p = str(tmp_path / 'sub' / 'dir' / 'rate.csv')
    f, w = open_rate_log(p)
    w.writerow([1.0, 0, 30.0])
    f.close()
    f, w = open_rate_log(p)
    w.writerow([2.0, 1, 0.0])
    f.close()
    rows = list(csv.reader(open(p)))
    assert rows[0] == ['t_wall', 'drone', 'hz', 'x', 'y', 'z'] == CSV_COLS
    assert len(rows) == 3


# ---------------------------------------------------------------- latest odom position per drone (VM diagnosis)
from real_map.odom_rate_logic import POS_COLS, csv_row  # noqa: E402


def test_position_columns_are_appended_after_hz():
    assert POS_COLS == ['x', 'y', 'z']
    assert CSV_COLS == ['t_wall', 'drone', 'hz', 'x', 'y', 'z']
    assert CSV_COLS[:3] == ['t_wall', 'drone', 'hz']          # existing readers keep working


def test_latest_position_is_kept_per_drone_and_survives_silent_periods():
    c = OdomRateCounter(3, 5.0)
    assert c.positions() == [None, None, None]
    c.on_msg(0, (1.0, 2.0, 3.0))
    c.on_msg(0, (1.5, 2.5, 5.0))
    c.on_msg(2, (-195.0, -33.0, 0.1))
    c.on_msg(1)                                               # a message without a position: count only
    assert c.positions() == [(1.5, 2.5, 5.0), None, (-195.0, -33.0, 0.1)]
    rows = c.rows(100.0)
    assert rows == [[100.0, 0, 0.4], [100.0, 1, 0.2], [100.0, 2, 0.2]]   # hz rows unchanged
    assert c.rows(105.0)[0][2] == 0.0 and c.positions()[0] == (1.5, 2.5, 5.0)


def test_csv_row_formats_position_or_leaves_it_empty():
    assert csv_row(100.0, 0, 30.0, (1.23456, -2.0, 5.0004)) == ['100.000', 0, 30.0, 1.235, -2.0, 5.0]
    assert csv_row(100.0, 1, 0.0, None) == ['100.000', 1, 0.0, '', '', '']
    assert csv_row(1.0, 2, 29.99999, None)[2] == 30.0


def test_unknown_drone_position_ignored():
    c = OdomRateCounter(2, 1.0)
    c.on_msg(5, (1.0, 1.0, 1.0))
    assert c.positions() == [None, None]
