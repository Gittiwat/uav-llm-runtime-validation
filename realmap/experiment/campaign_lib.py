"""Stage 6 campaign logic (no ROS): attempt classification, retries, resume, cost tally, key scan.

The driver (run_stage6.py) does the ROS work through subprocesses; everything that decides what
is recorded and what runs next lives here so it can be unit tested.
Failure handling follows the design doc section 3.7, stopping rules sections 3.8 and 8.
"""
import csv
import datetime
import json
import math
import os
import re
import traceback

import freeze

ATTEMPT_COLS = ['run_id', 'block', 'attempt', 'reason', 'retry', 'final', 'cost', 'wall_s',
                'terminal', 'rundir', 'started_at']
MAX_ATTEMPTS = 3            # first attempt + 2 retries
COST_CAP = 35.00            # USD, cumulative usage.cost over raw_llm/*.json; default (smoke, vmcheck, and
                            # a campaign whose freeze has no extra cost_cap_usd)
# design v6 section 8: driver cap = max($35, ceil(P x 1.25)) but not above $48, where P is the smoke
# projection (cost_projection.py); OpenRouter limit = cap + $2; over $48 -> stop before freeze
CAP_MIN, CAP_MAX, CAP_FACTOR, OPENROUTER_MARGIN = 35, 48, 1.25, 2
KEY_NEEDLE = b'sk-or'       # OpenRouter key prefix; must never appear in any run file
SCAN_CHUNK = 1 << 20
LLM_CONDS = ('Proposed', 'B2')
SMOKE_SCENE, SMOKE_N, SMOKE_SEEDS, SMOKE_COND = 'factory_hitech', 15, (901, 902), 'Proposed'
# VM check (implementation plan Task 4): one B1 and one Proposed run, never analysed. Seed 999 is
# outside the campaign seeds (301-320) and the smoke seeds (901-902), so its run_ids cannot match a
# campaign or smoke run; block -1 is outside the campaign blocks (1-10) and the smoke block (0).
VMCHECK_SEED, VMCHECK_BLOCK, VMCHECK_MODEL = 999, -1, 'claude-sonnet-4.6'

# reason -> retry (auth_error is special: the driver stops and does not record the attempt;
# True here means the run must be run again, with the same attempt number, when the campaign
# resumes). The other cut kinds (prompt_hash, http4xx, unclassified, outage, no_reply_streak) are
# decided by the driver and never recorded, so they have no entry here.
RETRY = {'ok': False, 'planner_died': True, 'abort': True, 'outer_timeout': True,
         'no_events': True, 'incomplete_events': True, 'all_calls_failed': False,
         'auth_error': True}

# ----------------------------------------------------------------- LLM-outage rule (design v5, 3.7)
LLM_TIMEOUT_S = 25.0        # llm_timeout passed to the orchestrator (section 3.5)
LLM_BASE_URL = 'https://openrouter.ai/api/v1'   # orchestrator_node llm_base_url default (not overridden)
OUTAGE_WAIT_S = 600.0       # pause after an outage cut; only tests may use another value
MAX_OUTAGE_PAUSES = 6       # pauses in a row; the 7th consecutive outage cut stops without pausing
NO_REPLY_STREAK_STOP = 3    # cross-model no-reply streak: the attempt that would make it 3 is cut
MODEL_NO_REPLY_STOP = 6     # per-model no-reply streak: stop after recording the 6th
TRANSIENT_HTTP = (408, 409, 429)                 # plus every 5xx
AUTH_HTTP = (401, 402, 403)
CUT_COLS = ['run_id', 'block', 'cond', 'model', 'attempt', 'reason', 'started_at', 'ended_at',
            'n_proposals', 'n_llm_errors', 'n_timeouts', 'http_codes', 'wait_index', 'cost', 'cut_dir']
STOP_COLS = ['stopped_at', 'rule', 'model', 'run_id', 'block', 'cond', 'attempt', 'recorded', 'dir']
_RE_TRANSPORT_HTTP = re.compile(r'^LLMTransportError: HTTP (\d+)\b')
_RE_REQUESTS_HTTP = re.compile(r'^HTTPError: (\d{3}) (?:Client|Server) Error\b')
_RE_ANY_HTTP = re.compile(r'\bHTTP (\d{3})\b')


def _http_kind(code: int) -> str:
    if code in TRANSIENT_HTTP or 500 <= code <= 599:
        return 'transient'
    if 400 <= code <= 499 and code not in AUTH_HTTP:
        return 'http4xx'
    return 'unknown'       # 401/402/403 never reach llm_error (LLMAuthError), 1xx-3xx: not expected


def llm_error_kind(text):
    """(kind, codes) of one PROPOSAL call.error text of an llm_error call, as written by the
    Stage 5 allocator (f'{type(exc).__name__}: {exc}'[:300]) from the llm_client messages:
      'LLMTransportError: connection: ...'                    -> transient, ['conn']
      'LLMTransportError: provider error in HTTP 200 body...' -> transient, [200]
      'LLMTransportError: HTTP <code>[: ...]'                 -> by code
      'HTTPError: <code> Client|Server Error: ...' (requests) -> by code
      'JSONDecodeError: ...' (requests, non-JSON HTTP 200 body)  -> transient, [200]
      'ChunkedEncodingError: ...' (requests, body broken off)     -> transient, ['conn']
    By code: 408, 409, 429 and 5xx transient; other 4xx except 401/402/403 'http4xx'; anything else
    (and every other text) 'unknown'. The text is read from its start, so a body cut at 300
    characters still classifies."""
    s = text if isinstance(text, str) else ''
    if s.startswith('LLMTransportError: connection: '):
        return 'transient', ['conn']
    if s.startswith('LLMTransportError: provider error in HTTP 200 body'):
        return 'transient', [200]
    # requests transport only: r.json() of an HTTP 200 body that is not JSON (an HTTP 200 without
    # readable choices; model content that is not JSON is an LLMParseError, never an llm_error), and a
    # body broken off while it is read (a connection failure)
    if s.startswith('JSONDecodeError: '):
        return 'transient', [200]
    if s.startswith('ChunkedEncodingError: '):
        return 'transient', ['conn']
    m = _RE_TRANSPORT_HTTP.match(s) or _RE_REQUESTS_HTTP.match(s)
    if m:
        code = int(m.group(1))
        return _http_kind(code), [code]
    return 'unknown', []


def _codes_str(codes) -> str:
    ints = sorted({c for c in codes if isinstance(c, int)})
    rest = sorted({str(c) for c in codes if not isinstance(c, int)})
    return ';'.join([str(c) for c in ints] + rest)


def llm_calls(events_csv: str) -> dict:
    """LLM calls of one attempt read from the PROPOSAL rows of events.csv (one row per finished
    request; the error text is only there, the metrics columns carry the status alone):
    n_proposals, n_replies (ok + parse_fail + shape_fail), n_llm_errors, n_timeouts,
    n_auth_errors, kinds {llm_error_kind: count} and http_codes (distinct codes of llm_error and
    auth_error rows, ';'-joined, 'conn' for a connection failure). Robust to partial files."""
    out = {'n_proposals': 0, 'n_replies': 0, 'n_llm_errors': 0, 'n_timeouts': 0, 'n_auth_errors': 0,
           'kinds': {}, 'http_codes': ''}
    if not os.path.isfile(events_csv):
        return out
    codes = []
    try:
        with open(events_csv, newline='', errors='ignore') as f:
            for r in csv.DictReader(f):
                if r.get('event_type') != 'PROPOSAL':
                    continue
                out['n_proposals'] += 1
                call = _extra(r).get('call')
                call = call if isinstance(call, dict) else {}
                st = call.get('status')
                if st in ('ok', 'parse_fail', 'shape_fail'):
                    out['n_replies'] += 1
                elif st == 'timeout':
                    out['n_timeouts'] += 1
                elif st == 'llm_error':
                    out['n_llm_errors'] += 1
                    kind, cs = llm_error_kind(call.get('error'))
                    out['kinds'][kind] = out['kinds'].get(kind, 0) + 1
                    codes += cs
                elif st == 'auth_error':
                    out['n_auth_errors'] += 1
                    codes += [int(c) for c in _RE_ANY_HTTP.findall(str(call.get('error') or ''))[:1]]
    except csv.Error:
        pass
    out['http_codes'] = _codes_str(codes)
    return out


def _requests_replies(row: dict):
    requests = max(_int(row.get('n_llm_calls')), _int(row.get('n_proposals')))
    replies = _int(row.get('n_calls_ok')) + _int(row.get('n_parse_fail')) + _int(row.get('n_shape_fail'))
    return requests, replies


def llm_cut_reason(cond: str, metrics_row, events_csv: str):
    """Cut decision of the LLM rows of section 3.7 for one attempt, checked only for Proposed/B2
    with a metrics row (as Stage 5): 'http4xx' (an llm_error with another HTTP 4xx), then
    'unclassified' (an llm_error whose kind cannot be told), then 'outage' (no reply, >= 1
    llm_error and every llm_error transient); None otherwise. The first two stop at once even
    when the attempt also has replies. Error kinds come from events.csv, replies from the
    metrics row (both are counts of the same PROPOSAL rows)."""
    if cond not in LLM_CONDS or metrics_row is None:
        return None
    calls = llm_calls(events_csv)
    kinds = calls['kinds']
    if kinds.get('http4xx'):
        return 'http4xx'
    if kinds.get('unknown'):
        return 'unclassified'
    _req, replies = _requests_replies(metrics_row)
    if replies == 0 and calls['n_llm_errors'] > 0 and _int(metrics_row.get('n_llm_errors')) > 0:
        return 'outage'
    return None


def reply_state(cond: str, metrics_row):
    """What an attempt does to the no-reply counters (3.7): 'reply' (resets), 'no_reply'
    (counts), or None (no change: B1/B1r, no metrics row, or no LLM request,
    max(n_llm_calls, n_proposals) = 0)."""
    if cond not in LLM_CONDS or metrics_row is None:
        return None
    requests, replies = _requests_replies(metrics_row)
    if requests <= 0:
        return None
    return 'reply' if replies > 0 else 'no_reply'


class OutageGuard:
    """The three counters of section 3.7, in memory only: all start at 0 when the driver starts
    and the 600 s pause resets none of them.
      outage_cuts  consecutive outage cuts without a recorded Proposed/B2 attempt with a reply
                   in between (pause after cuts 1-6, stop without pausing at the 7th)
      streak       members of the cross-model no-reply streak, in run order
      model_streak {model: members of that model's no-reply streak}
    Only recorded attempts are passed to on_recorded; cut attempts change nothing except
    outage_cuts (on_outage_cut)."""

    def __init__(self):
        self.outage_cuts = 0
        self.streak = []
        self.model_streak = {}

    def on_outage_cut(self) -> int:
        self.outage_cuts += 1
        return self.outage_cuts

    def pause_allowed(self) -> bool:
        return self.outage_cuts <= MAX_OUTAGE_PAUSES

    def would_stop_streak(self, state) -> bool:
        """True when recording this attempt (reply_state) would make the cross-model streak 3."""
        return state == 'no_reply' and len(self.streak) + 1 >= NO_REPLY_STREAK_STOP

    def on_recorded(self, cond, model, state, member):
        """Update after an attempt was recorded. Returns the model's streak members when it has
        just reached MODEL_NO_REPLY_STOP (the campaign stops after recording), else None."""
        if state is None or cond not in LLM_CONDS:
            return None
        ms = self.model_streak.setdefault(model, [])
        if state == 'reply':
            self.streak.clear()
            ms.clear()
            self.outage_cuts = 0
            return None
        self.streak.append(member)
        ms.append(member)
        return list(ms) if len(ms) >= MODEL_NO_REPLY_STOP else None



class MetricsError(Exception):
    """events.csv has a COMPLETE/ABORT row but the metrics code could not read it: a systematic
    problem (e.g. drift in the installed package) that must stop the campaign, not be retried."""


# ----------------------------------------------------------------- run identity
def run_id_for(row: dict) -> str:
    """Same run_id as exp_plan.build_plan for a run_order row."""
    cond = row['cond']
    rid = f"{cond}_RM6_{row['scene']}_T{int(row['n'])}_s{int(row['seed'])}"
    if cond in LLM_CONDS:
        if not row.get('model'):
            raise ValueError(f"{rid}: condition {cond} needs a model")
        rid += f"__{row['model']}"
    return rid


def read_run_order(path: str) -> list:
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('block', 'order', 'seed', 'n'):
            r[k] = int(r[k])
        r['model'] = r.get('model') or ''
    return rows


def select_blocks(rows: list, blocks) -> list:
    """Rows of the given blocks, in run order (block, then order)."""
    want = {int(b) for b in blocks}
    return sorted((r for r in rows if int(r['block']) in want),
                  key=lambda r: (int(r['block']), int(r['order'])))


def smoke_rows(models: list) -> list:
    rows = []
    for m in models:
        for seed in SMOKE_SEEDS:
            rows.append({'block': 0, 'order': len(rows) + 1, 'scene': SMOKE_SCENE, 'seed': seed,
                         'n': SMOKE_N, 'cond': SMOKE_COND, 'model': m})
    return rows


def vmcheck_rows(models: list) -> list:
    """B1 then Proposed (first of models), factory_hitech, seed 999, 15 targets, block -1."""
    base = {'block': VMCHECK_BLOCK, 'scene': SMOKE_SCENE, 'seed': VMCHECK_SEED, 'n': SMOKE_N}
    return [{**base, 'order': 1, 'cond': 'B1', 'model': ''},
            {**base, 'order': 2, 'cond': 'Proposed', 'model': models[0]}]


def attempt_dir(base: str, run_id: str, attempt: int) -> str:
    return os.path.join(base, 'runs', run_id, f'attempt_{int(attempt)}')


# ----------------------------------------------------------------- classification
def planner_died(swarm_log: str) -> bool:
    """Same rule as the pilot driver."""
    try:
        with open(swarm_log, errors='ignore') as f:
            txt = f.read()
    except OSError:
        return False
    return ('process has died' in txt and 'ego_planner_node' in txt) or \
           ('has already been added to an executor' in txt)


def _extra(row: dict) -> dict:
    try:
        v = json.loads(row.get('extra') or '{}')
    except (TypeError, ValueError):
        return {}
    return v if isinstance(v, dict) else {}


def _int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def _scan_events(events_csv: str) -> dict:
    """What can be read from events.csv without the metrics code (robust to partial files)."""
    out = {'exists': False, 'empty': True, 'terminal': None, 'auth_errors': 0}
    if not os.path.isfile(events_csv):
        return out
    out['exists'] = True
    if os.path.getsize(events_csv) == 0:
        return out
    out['empty'] = False
    try:
        with open(events_csv, newline='', errors='ignore') as f:
            for r in csv.DictReader(f):
                et = r.get('event_type')
                if et in ('COMPLETE', 'ABORT'):
                    out['terminal'] = et
                    out['auth_errors'] += _int(_extra(r).get('n_auth_errors'))
                elif et == 'PROPOSAL':
                    call = _extra(r).get('call')
                    if isinstance(call, dict) and call.get('status') == 'auth_error':
                        out['auth_errors'] += 1
    except csv.Error:
        pass
    return out


def compute_metrics(events_csv: str, config: dict, planner_crash: bool, compute_run):
    """metrics.compute_run(events_csv, None, config, planner_crash), or None when there is no
    events.csv or the log has no COMPLETE/ABORT row and compute_run fails on it (e.g. header-only).
    Raises MetricsError (with the traceback text) when the log has a terminal row and still fails."""
    if not os.path.isfile(events_csv):
        return None
    try:
        return compute_run(events_csv, None, config, planner_crash=planner_crash)
    except Exception as exc:  # noqa: BLE001
        if _scan_events(events_csv)['terminal'] is None:
            return None          # incomplete log: classify_attempt labels it incomplete_events
        raise MetricsError(f"compute_run failed on {events_csv} although it has a terminal row: "
                           f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}") from exc


def classify_attempt(events_csv: str, swarm_log: str, timed_out: bool, metrics_row):
    """(reason, retry) for one attempt. Precedence: auth_error > planner_died > outer_timeout >
    no_events > incomplete_events > abort > all_calls_failed > ok. The driver checks the cut rules
    of design v5 3.7 between auth_error and planner_died (prompt_hash, then llm_cut_reason, then
    the no-reply streak), so an attempt reaching planner_died..ok here may still be cut."""
    ev = _scan_events(events_csv)
    row = metrics_row or {}
    if _int(row.get('n_auth_errors')) > 0 or ev['auth_errors'] > 0:
        reason = 'auth_error'
    elif planner_died(swarm_log):
        reason = 'planner_died'
    elif timed_out:
        reason = 'outer_timeout'
    elif not ev['exists'] or ev['empty']:
        reason = 'no_events'
    elif ev['terminal'] is None:
        reason = 'incomplete_events'
    elif metrics_row is None:
        raise MetricsError(f"{events_csv} has a {ev['terminal']} row but no metrics row was given")
    elif ev['terminal'] == 'ABORT':
        reason = 'abort'
    elif _all_calls_failed(row):
        reason = 'all_calls_failed'
    else:
        reason = 'ok'
    return reason, RETRY[reason]


def _all_calls_failed(row: dict) -> bool:
    """LLM run in which requests were made and none returned status 'ok'. Requests are counted
    both as n_llm_calls (completed calls) and n_proposals (one PROPOSAL row per finished request,
    timeouts and transport errors included), so a run whose calls all timed out also counts."""
    if row.get('condition') not in LLM_CONDS and row.get('n_llm_calls') in (None, ''):
        return False
    requests = max(_int(row.get('n_llm_calls')), _int(row.get('n_proposals')))
    return requests > 0 and _int(row.get('n_calls_ok')) == 0


def cap_from_projection(p: float):
    """(driver cap in whole dollars, OpenRouter limit, ok) from the smoke projection P (design 8):
    cap = max(CAP_MIN, ceil(P * CAP_FACTOR)); ok False (cap and limit None) when that exceeds CAP_MAX."""
    raw = math.ceil(round(float(p) * CAP_FACTOR, 9))      # round: no float noise at an exact dollar
    if raw > CAP_MAX:
        return None, None, False
    cap = max(CAP_MIN, raw)
    return cap, cap + OPENROUTER_MARGIN, True


def cost_cap_problem(v):
    """None when v is a valid frozen cost cap (a whole number of dollars, CAP_MIN <= v <= CAP_MAX, as
    cap_from_projection gives; 40.0 is accepted, 40.5 is not), else why not."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return f'cost_cap_usd {v!r} is not a number'
    if float(v) != math.floor(v):
        return f'cost_cap_usd {v} is not a whole number of dollars'
    if not CAP_MIN <= v <= CAP_MAX:
        return f'cost_cap_usd {v} outside {CAP_MIN}..{CAP_MAX}'
    return None


def manifest_cost_cap(manifest):
    """(cap in USD, problem): the freeze extra cost_cap_usd when present, else COST_CAP."""
    extra = (manifest or {}).get('extra') or {}
    if 'cost_cap_usd' not in extra:
        return COST_CAP, None
    v = extra['cost_cap_usd']
    prob = cost_cap_problem(v)
    return (None, prob) if prob else (float(v), None)


def is_final(retry: bool, attempt: int) -> bool:
    return (not retry) or int(attempt) >= MAX_ATTEMPTS


# ----------------------------------------------------------------- cost
def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return 0.0
    v = float(v)
    return v if math.isfinite(v) else 0.0


def run_cost(raw_llm_dir: str) -> float:
    """Sum of usage.cost over raw_llm_dir/*.json; 0.0 for a missing dir, file, key or null."""
    if not os.path.isdir(raw_llm_dir):
        return 0.0
    total = 0.0
    for name in sorted(os.listdir(raw_llm_dir)):
        path = os.path.join(raw_llm_dir, name)
        if not name.endswith('.json') or not os.path.isfile(path):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        usage = data.get('usage') if isinstance(data, dict) else None
        if isinstance(usage, dict):
            total += _num(usage.get('cost'))
    return total


def attempt_cost(raw_llm_dir: str, metrics_row) -> float:
    """Cost of one attempt: the larger of the raw_llm sum and the run's cost_total from the
    terminal row (compute_run). Late replies are billed and counted in cost_total but have no raw
    file, so the raw sum alone can undercount."""
    raw_sum = run_cost(raw_llm_dir)
    v = (metrics_row or {}).get('cost_total')
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            v = None
    return max(raw_sum, _num(v))


def load_state(path: str) -> dict:
    """campaign_state.json: cost_total (sum of runs), updated_at, runs {rundir rel. to base: cost}."""
    if not os.path.exists(path):
        return {'cost_total': 0.0, 'updated_at': '', 'runs': {}}
    with open(path) as f:
        s = json.load(f)
    s.setdefault('runs', {})
    s['cost_total'] = float(sum(s['runs'].values()))
    return s


def save_state(path: str, state: dict) -> None:
    state['cost_total'] = round(float(sum(state['runs'].values())), 6)
    state['updated_at'] = datetime.datetime.now().isoformat(timespec='seconds')
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def add_cost(state: dict, key: str, cost: float) -> bool:
    """Count the cost of one attempt folder once. False if it was already counted."""
    if key in state['runs']:
        return False
    state['runs'][key] = float(cost)
    state['cost_total'] = float(sum(state['runs'].values()))
    return True


def rename_cost(state: dict, old: str, new: str) -> None:
    if old in state['runs']:
        state['runs'][new] = state['runs'].pop(old)


def begin_move(state: dict, old: str, new: str) -> None:
    """Record, before a folder is renamed, that its cost key moves from old to new (both
    relative to base); the caller saves the state, renames, then calls rename_cost and end_move."""
    state['pending_move'] = {'old': old, 'new': new}


def end_move(state: dict) -> None:
    state.pop('pending_move', None)


def finish_pending_move(state: dict, base: str):
    """After a crash between begin_move and end_move: if the folder was renamed, move its cost key
    (so reconcile_costs does not count it a second time); if not, the key stays with the folder.
    Returns the pending record or None. Call before reconcile_costs."""
    pm = state.pop('pending_move', None)
    if not pm:
        return None
    if os.path.isdir(os.path.join(base, pm['new'])) and not os.path.exists(os.path.join(base, pm['old'])):
        rename_cost(state, pm['old'], pm['new'])
    return pm


def reconcile_costs(state: dict, base: str) -> list:
    """Count every attempt folder under base/runs that the state does not know yet (runs cut by a
    crash of the driver). Returns the keys added."""
    added = []
    root = os.path.join(base, 'runs')
    if not os.path.isdir(root):
        return added
    for rid in sorted(os.listdir(root)):
        rdir = os.path.join(root, rid)
        if not os.path.isdir(rdir):
            continue
        for att in sorted(os.listdir(rdir)):
            adir = os.path.join(rdir, att)
            if not (att.startswith('attempt_') and os.path.isdir(adir)):
                continue
            key = os.path.relpath(adir, base)
            if add_cost(state, key, run_cost(os.path.join(adir, 'raw_llm'))):
                added.append(key)
    return added


# ----------------------------------------------------------------- attempts.csv and resume
def _append_csv(path: str, cols: list, rows: list) -> None:
    """Append-only, header once, flushed and fsynced before returning."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator='\n')
        if new:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, '') for k in cols})
        f.flush()
        os.fsync(f.fileno())


def append_attempt(path: str, row: dict) -> None:
    _append_csv(path, ATTEMPT_COLS, [row])


def append_cut(path: str, row: dict) -> None:
    """One row of cut_attempts.csv (CUT_COLS): an attempt that was cut and not recorded."""
    _append_csv(path, CUT_COLS, [row])


def append_stops(path: str, rows: list) -> None:
    """stops.csv (STOP_COLS): one row per member of the no-reply streak that stopped the
    campaign (rule no_reply_streak3 or model_no_reply6); recorded 1 = the attempt is in
    attempts.csv (data), 0 = the attempt that was cut (dir is then its cut folder)."""
    _append_csv(path, STOP_COLS, rows)


def cut_folders_without_row(base: str, cuts_csv: str, tags) -> list:
    """(relative folder, run_id, attempt, tag) of every kept cut folder runs/<run_id>/attempt_<k>_<tag><time>
    that cut_attempts.csv does not name (its row was lost in a crash), sorted."""
    pat = re.compile(r'^attempt_(\d+)_(' + '|'.join(re.escape(t) for t in tags) + r')\d+(?:_\d+)?$')
    named = {r.get('cut_dir') for r in read_cuts(cuts_csv)}
    out = []
    root = os.path.join(base, 'runs')
    if not os.path.isdir(root):
        return out
    for rid in sorted(os.listdir(root)):
        rdir = os.path.join(root, rid)
        if not os.path.isdir(rdir):
            continue
        for name in sorted(os.listdir(rdir)):
            m = pat.match(name)
            rel = f'runs/{rid}/{name}'
            if m and os.path.isdir(os.path.join(rdir, name)) and rel not in named:
                out.append((rel, rid, int(m.group(1)), m.group(2)))
    return out


def read_cuts(path: str) -> list:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        if r.fieldnames != CUT_COLS:
            raise ValueError(f"cut_attempts.csv: header {r.fieldnames} != {CUT_COLS}")
        return list(r)


def _flag(v, what):
    s = str(v).strip().lower()
    if s in ('1', 'true'):
        return True
    if s in ('0', 'false'):
        return False
    raise ValueError(f"attempts.csv: bad {what} value {v!r}")


def read_attempts(path: str) -> list:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        if r.fieldnames != ATTEMPT_COLS:
            raise ValueError(f"attempts.csv: header {r.fieldnames} != {ATTEMPT_COLS}")
        rows = list(r)
    for i, row in enumerate(rows, start=2):
        if None in row or any(row[c] is None for c in ATTEMPT_COLS):
            raise ValueError(f"attempts.csv line {i}: incomplete row {row} (fix by hand)")
        row['attempt'] = int(row['attempt'])
        row['final'] = _flag(row['final'], 'final')
        row['retry'] = _flag(row['retry'], 'retry')
    return rows


def next_attempts(run_order: list, attempts_csv: str) -> list:
    """Remaining (row, attempt_number) in run order; attempts.csv is the source of truth.
    A run whose last attempt is final is done; with k non-final attempts, attempt k+1 is next."""
    ids = [run_id_for(r) for r in run_order]
    if len(set(ids)) != len(ids):
        raise ValueError('run order has duplicate run_ids')
    hist = {}
    for a in read_attempts(attempts_csv):
        hist.setdefault(a['run_id'], []).append(a)
    out = []
    for row, rid in zip(run_order, ids):
        recs = hist.get(rid, [])
        nums = [a['attempt'] for a in recs]
        if nums != list(range(1, len(nums) + 1)):
            raise ValueError(f"{rid}: attempts {nums} are not 1..k in order (fix attempts.csv)")
        if any(a['final'] for a in recs[:-1]):
            raise ValueError(f"{rid}: an attempt follows a final one (fix attempts.csv)")
        if recs and recs[-1]['final']:
            continue
        if len(recs) >= MAX_ATTEMPTS:
            raise ValueError(f"{rid}: {len(recs)} attempts and none final (fix attempts.csv)")
        out.append((row, len(recs) + 1))
    return out


# ----------------------------------------------------------------- key scan and freeze
def scan_for_key(folder: str, needle: bytes = KEY_NEEDLE) -> list:
    """Files under folder whose bytes contain needle."""
    hits = []
    if not os.path.isdir(folder):
        return hits
    keep = len(needle) - 1
    for dirpath, _dirs, files in os.walk(folder):
        for name in sorted(files):
            path = os.path.join(dirpath, name)
            try:
                with open(path, 'rb') as f:
                    tail = b''
                    while True:
                        chunk = f.read(SCAN_CHUNK)
                        if not chunk:
                            break
                        if needle in tail + chunk:
                            hits.append(path)
                            break
                        tail = chunk[-keep:] if keep else b''
            except OSError:
                hits.append(path)   # unreadable: cannot prove it is clean
    return sorted(hits)


SCENE_FREEZE_TAG = {'factory_hitech': 'factory', 'farm_nonmuang': 'farm'}


def used_runtime_files(config: str, scene_root: str) -> dict:
    """{freeze key: path} of the config and scene files the driver and the launch actually read
    (--config, and scene.yaml / objects.json under --scene-root)."""
    out = {'stage5_yaml': config}
    for scene, tag in SCENE_FREEZE_TAG.items():
        out[f'scene_yaml_{tag}'] = os.path.join(scene_root, scene, 'scene.yaml')
        out[f'objects_json_{tag}'] = os.path.join(scene_root, scene, 'objects.json')
    return out


def prompt_hash_values(events_csv: str) -> set:
    """Distinct prompt_hash values over every row of events.csv, stripped, an empty value kept as ''
    (empty set for a missing file or a log without rows). Used by the campaign check below and by
    smoke_check.py, so both read the same rows the same way."""
    if not os.path.isfile(events_csv):
        return set()
    with open(events_csv, newline='', errors='ignore') as f:
        return {(r.get('prompt_hash') or '').strip() for r in csv.DictReader(f)}


def prompt_hash_mismatch(events_csv: str, expected: str):
    """None when every row of events.csv carries the frozen prompt hash (or the log has no rows);
    otherwise the sorted distinct prompt_hash values found (an LLM run with another prompt; an
    empty value counts as another one)."""
    found = prompt_hash_values(events_csv)
    if not found or found == {str(expected)}:
        return None
    return sorted(found)


def freeze_problems(manifest: dict, freeze_map: dict, today=None, run_order_path: str = None,
                    used: dict = None) -> list:
    """verify_freeze with paths from the freeze map (key -> path on this machine). With
    run_order_path, the run order the driver actually reads must be the frozen run_order_csv.
    With used ({freeze key: path the driver or launch reads}, see used_runtime_files), each such
    path must be the freeze map's file for that key (same real path, not just a copy), every
    freeze.RUNTIME_KEYS entry must be in the manifest, and the manifest extra must hold the
    prompt_hash the LLM runs are compared with."""
    missing = [f"{k}: not in freeze map" for k in sorted(manifest['files']) if k not in freeze_map]

    def resolve(key):
        return os.path.expanduser(str(freeze_map.get(key, '')))
    probs = missing + freeze.verify_freeze(manifest, resolve, today=today)
    if run_order_path is not None:
        frozen = manifest['files'].get('run_order_csv')
        if frozen is None:
            probs.append('run_order_csv: not in freeze manifest')
        elif not os.path.isfile(run_order_path):
            probs.append(f'run order {run_order_path}: missing file')
        elif freeze.sha256_file(run_order_path) != frozen['sha256']:
            probs.append(f'run order {run_order_path}: sha256 differs from frozen run_order_csv')
    if used is not None:
        probs += [f'{k}: not in freeze manifest' for k in freeze.RUNTIME_KEYS if k not in manifest['files']]
        for key, path in sorted(used.items()):
            if key in freeze_map and os.path.realpath(resolve(key)) != \
                    os.path.realpath(os.path.expanduser(str(path))):
                probs.append(f'{key}: the file the driver reads is not the frozen file in the freeze map')
        if not str((manifest.get('extra') or {}).get('prompt_hash') or '').strip():
            probs.append('prompt_hash: not in freeze manifest extra')
    _cap, cap_prob = manifest_cost_cap(manifest)
    if cap_prob:
        probs.append(f'{cap_prob} in freeze manifest extra')
    return probs
