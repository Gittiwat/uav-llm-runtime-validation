"""Stage 5 manuscript tables, built only from the pre-registered analysis output.

usage: python3 tables_stage5.py --analysis DIR --out DIR
writes tables_stage5.json (cell values) and tables_stage5.md (preview)
"""
import argparse
import json
import math
import os
import re

import pandas as pd

from plot_stage5 import MODELS, check_partA, parse_report, wilson


def parse_extra(path):
    txt = open(path).read()
    out = {}
    for block in txt.split('######## model ')[1:]:
        m = block.split()[0]
        g = re.search(r'Holm across models', txt)
        r = {}
        g = re.search(r'first-attempt success \(descriptive\) Proposed (\d+)/(\d+), B1 (\d+)/(\d+)', block)
        r['succ_p'], r['succ_n'], r['succ_b1'] = int(g.group(1)), int(g.group(2)), int(g.group(3))
        g = re.search(r'call latency median of run means ([\d.]+) \| max ([\d.]+) \| cost USD ([\d.]+)', block)
        r['lat_med'], r['lat_max'], r['cost'] = map(float, g.groups())
        g = re.search(r'Proposed executed pairs from the LLM (\d+)/(\d+)', block)
        r['llm_pairs'], r['all_pairs'] = int(g.group(1)), int(g.group(2))
        out[m] = r
    for m in MODELS:
        g = re.search(rf'  {re.escape(m)}: discordant B2-only (\d+), Proposed-only (\d+), p ([\d.e+-]+), '
                      rf'p_holm ([\d.e+-]+) -> (supported|not supported)', txt)
        out[m].update(b10=int(g.group(1)), b01=int(g.group(2)), p=float(g.group(3)),
                      p_holm=float(g.group(4)), h51=g.group(5))
    return out


def parse_replay(path):
    txt = open(path).read()
    out = {m: {} for m in MODELS}
    for m in MODELS:
        g = re.search(rf'  {re.escape(m)}: valid after repair (\d+)/(\d+) = .*?correct after repair (\d+)/(\d+)', txt)
        out[m].update(rep_valid=int(g.group(1)), rep_n=int(g.group(2)), rep_corr=int(g.group(3)))
        g = re.search(rf'  {re.escape(m)}: identical pair sets (\d+)/(\d+); violation agreement ([\d.]+); kappa (\S+)', txt)
        out[m].update(rt_same=int(g.group(1)), rt_n=int(g.group(2)), rt_agree=float(g.group(3)),
                      rt_kappa=None if g.group(4) == 'nan' else float(g.group(4)))
    g = re.findall(r'  (\S+-think): violations (\d+)/(\d+) vs P0 (\d+)/(\d+); .*?p_cluster=([\d.e+-]+) .*?non-ok (\d+) vs P0 (\d+)', txt)
    think = [dict(arm=a, v=int(b), n=int(c), v0=int(d), p=float(f), nonok=int(h)) for a, b, c, d, e, f, h, i in g]
    return out, think


def fmt_p(p):
    if p < 1e-3:
        e = int(math.floor(math.log10(p)))
        return f'{p / 10 ** e:.1f}×10^{e}'
    return f'{p:.3g}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rep = parse_report(os.path.join(a.analysis, 'results_partA.txt'))
    ext = parse_extra(os.path.join(a.analysis, 'results_partA.txt'))
    runs = pd.read_csv(os.path.join(a.analysis, 'partA_runs.csv'), low_memory=False)
    check_partA(runs, rep)
    rpl, think = parse_replay(os.path.join(a.analysis, 'results_replay.txt'))
    rs = pd.read_csv(os.path.join(a.analysis, 'replay_summary.csv'))
    order = sorted(MODELS, key=lambda m: -rep[m]['b2_k'] / rep[m]['b2_n'])

    t2, t3, t4 = [], [], []
    for m in order:
        r, e, q = rep[m], ext[m], rpl[m]
        assert e['b10'] == r['b2_k'] and e['b01'] == r['pr_k'] == 0, m
        lo, hi = wilson(r['b2_k'], r['b2_n'])
        plo, phi = wilson(r['pr_k'], r['pr_n'])
        t2.append({'Model': m,
                   'B2 runs ≥1 violation': f"{r['b2_k']}/{r['b2_n']} ({100*r['b2_k']/r['b2_n']:.1f}%, {100*lo:.1f}–{100*hi:.1f})",
                   'Proposed runs ≥1 violation': f"{r['pr_k']}/{r['pr_n']} (0.0%, {100*plo:.1f}–{100*phi:.1f})",
                   'McNemar p (Holm)': f"{fmt_p(e['p_holm'])}",
                   'H5-1': e['h51'],
                   'B2 violating commands LLM error / stale / total': f"{r['llm']} / {r['stale']} / {r['tot']}",
                   'Proposed pairs from the LLM': f"{e['llm_pairs']}/{e['all_pairs']} ({100*e['llm_pairs']/e['all_pairs']:.1f}%)"})
        t3.append({'Model': m,
                   'First-attempt success Proposed (B1)': f"{e['succ_p']}/{e['succ_n']} ({e['succ_b1']}/{e['succ_n']})",
                   'Total path difference median (m)': f"{r['tp_med']:.2f}",
                   'One-sided 95% upper bound (m)': f"{r['tp_up']:.2f}",
                   'Family-wise upper bound (m)': f"{r['tp_fw']:.2f}",
                   'Non-inferior (margin 2.857 m)': 'yes' if r['ni'] == 'MET' else 'no',
                   'Makespan difference median (s) [95% CI]': f"{r['ms_med']:.1f} [{r['ms_lo']:.1f}, {r['ms_hi']:.1f}]",
                   'LLM call latency median (s)': f"{e['lat_med']:.2f}",
                   'API cost (USD)': f"{e['cost']:.2f}"})
        p0 = rs[(rs.model == m) & (rs.variant == 'P0')].iloc[0]
        vlo, vhi = wilson(int(p0.viol), int(p0.n_ok))
        t4.append({'Model': m,
                   'P0 violation rate': f"{int(p0.viol)}/{int(p0.n_ok)} ({100*p0.viol/p0.n_ok:.1f}%, {100*vlo:.1f}–{100*vhi:.1f})",
                   'P0 correct answers': f"{int(p0.correct_all_states)}/{int(p0.n_all_states)} ({100*p0.correct_all_states/p0.n_all_states:.1f}%)",
                   'P0 unusable replies': f"{int(p0.non_ok)}",
                   'Repair valid': f"{q['rep_valid']}/{q['rep_n']}",
                   'Repair correct': f"{q['rep_corr']}/{q['rep_n']}",
                   'Test-retest identical (kappa)': f"{q['rt_same']}/{q['rt_n']} ({'n/a' if q['rt_kappa'] is None else format(q['rt_kappa'], '.2f')})"})
    data = {'order': order, 'table_safety': t2, 'table_performance': t3, 'table_replay': t4,
            'reasoning_arm': think,
            'b1_success': f"{ext[order[0]]['succ_b1']}/{ext[order[0]]['succ_n']}"}
    os.makedirs(a.out, exist_ok=True)
    json.dump(data, open(os.path.join(a.out, 'tables_stage5.json'), 'w'), indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, 'tables_stage5.md'), 'w') as f:
        for name in ('table_safety', 'table_performance', 'table_replay'):
            rows = data[name]
            cols = list(rows[0])
            f.write(f'\n### {name}\n\n| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
            for r in rows:
                f.write('| ' + ' | '.join(r[c] for c in cols) + ' |\n')
        f.write(f'\nreasoning arm: {think}\n')
    print(open(os.path.join(a.out, 'tables_stage5.md')).read())


if __name__ == '__main__':
    main()
