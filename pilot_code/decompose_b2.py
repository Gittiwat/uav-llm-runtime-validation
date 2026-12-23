"""Split the B2 range violations of the Stage 4 pilot into model errors and stale pairs (exploratory).

usage: python decompose_b2.py RUNS_S4_FULL OUT_CSV

For every executed B2 command that broke the cap of its drone: the submission time is the decision time minus
the call latency; llm_flagged is True when the proposal applied at that moment already carried a max_range
problem for that pair; submitted_before_event is True when the proposal was sent before the S4 event.
"""
import json
import os
import re
import sys

import pandas as pd

root, out = sys.argv[1:3]
A = pd.read_csv(os.path.join(root, 'attempts_log.csv'))
fin = A[A.condition == 'B2'].sort_values('attempt').groupby('seed').tail(1)
rows = []
for a in fin.itertuples():
    run = os.path.basename(a.rundir.rstrip('/'))
    e = pd.read_csv(os.path.join(root, run, 'events.csv'))
    t_ev = e[e.event_type == 'EVENT_INJECT'].time.iloc[0]
    for x in e[e.event_type == 'ASSIGN'].itertuples():
        if not json.loads(x.extra).get('range_violation'):
            continue
        dec = e[(e.event_type == 'DECISION') & (e.time <= x.time)].iloc[-1]
        prop = json.loads(e[(e.event_type == 'PROPOSAL') & (e.time <= x.time)].iloc[-1].extra)
        pat = re.compile(rf'drone {int(x.drone_id)}->target {int(x.target_id)} .*max_range')
        sub = dec.time - dec.llm_latency
        rows.append(dict(run=re.sub(r'_try\d+$', '', run), seed=a.seed, t_assign=x.time, t_ev=t_ev, approx_submit=round(sub, 2),
                         llm_flagged=any(pat.search(p) for p in prop['problems']), submitted_before_event=bool(sub < t_ev)))
R = pd.DataFrame(rows).sort_values(['seed', 't_assign'])
R.to_csv(out, index=False)
n = len(R)
print(f"{R.llm_flagged.sum()}/{n} already broke the cap on the state sent; {(~R.llm_flagged).sum()}/{n} stale; "
      f"runs with at least one model error: {R[R.llm_flagged].run.nunique()}/60")
