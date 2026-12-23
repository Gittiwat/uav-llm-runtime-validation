"""Stage 5 result figures (300 dpi PNG + vector PDF).

usage:
  python3 plot_stage5.py --analysis DIR --out DIR

DIR (input) is the folder written by analysis/analyze_stage5.py and copied to
stage5_data/analysis: results_partA.txt, partA_runs.csv, replay_summary.csv,
margins.json. Nothing is recomputed that the pre-registered analysis reports:
the non-inferiority bounds and makespan intervals are read from
results_partA.txt; run counts, Wilson intervals and replay rates are taken from
the CSV files and checked against the text report before plotting.

Figures
  fig_s5_safety.png      H5-1 (S4): B2 vs Proposed runs with >=1 executed range
                         violation, and where the B2 violations came from
  fig_s5_performance.png H5-2 (S4): non-inferiority of total path and the
                         wall-clock makespan cost against B1
  fig_s5_replay.png      Part B replay: violation rate and correct-answer rate
                         per model and prompt variant
Style: solid lines only, green and red, legend below the axes, equal panels,
no panel letters, axis text >= 14 pt.
"""
import argparse
import json
import math
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

GREEN = '#176B35'      # validated pair (OKLab CVD dE 7.7, normal 31.9);
RED = '#E65A5A'        # secondary encoding (hatch, marker, labels) always added
RED_LIGHT = '#F6C9C9'
INK = '#222222'
MUTED = '#666666'
GRID = '#E3E3E3'
MODELS = ['deepseek-chat', 'deepseek-v4-pro', 'claude-sonnet-4.6', 'gpt-4.1-mini',
          'mistral-small-3.2', 'llama-3.3-70b', 'gpt-oss-120b']
VARIANTS = ['P0', 'P1', 'P2', 'P3', 'P4', 'P5']

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.labelsize': 16,
    'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14,
    'axes.edgecolor': MUTED, 'axes.linewidth': 1.0, 'axes.labelcolor': INK,
    'xtick.color': INK, 'ytick.color': INK, 'savefig.dpi': 300,
    'lines.linestyle': '-', 'hatch.color': RED, 'hatch.linewidth': 1.2})


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def parse_report(path):
    """Per model: H5-1 counts, NI numbers and makespan interval from the report."""
    txt = open(path).read()
    out = {}
    for block in txt.split('######## model ')[1:]:
        m = block.split()[0]
        r = {}
        g = re.search(r'B2: (\d+)/(\d+) = ', block)
        r['b2_k'], r['b2_n'] = int(g.group(1)), int(g.group(2))
        g = re.search(r'Proposed: (\d+)/(\d+) = [\d.]+ Wilson95', block)
        r['pr_k'], r['pr_n'] = int(g.group(1)), int(g.group(2))
        g = re.search(r'median diff (-?[\d.]+) m, one-sided 95% bootstrap upper bound '
                      r'(-?[\d.]+) m \(family-wise over \d+ models: (-?[\d.]+) m\)', block)
        r['tp_med'], r['tp_up'], r['tp_fw'] = map(float, g.groups())
        g = re.search(r'non-inferiority total_path, margin ([\d.]+) m: (MET|NOT MET) \| '
                      r'family-wise: (MET|NOT MET)', block)
        r['margin'], r['ni'], r['ni_fw'] = float(g.group(1)), g.group(2), g.group(3)
        g = re.search(r'latency cost, wall-clock makespan \(descriptive\) pairs (\d+): median diff '
                      r'(-?[\d.]+) s boot95 \[(-?[\d.]+), (-?[\d.]+)\] \(B1 median ([\d.]+) s\)', block)
        r['ms_n'] = int(g.group(1))
        r['ms_med'], r['ms_lo'], r['ms_hi'], r['b1_ms'] = map(float, g.groups()[1:])
        g = re.search(r"B2: totals \{'executed_range_violations': (\d+), 'exec_viol_llm': (\d+), "
                      r"'exec_viol_stale': (\d+), 'exec_viol_fallback': (\d+)\}", block)
        r['tot'], r['llm'], r['stale'], r['fb'] = map(int, g.groups())
        out[m] = r
    return out


def check_partA(runs, rep):
    """Counts from partA_runs.csv (first attempts, S4) must equal the report."""
    s4 = runs[runs.scenario == 'S4']
    for m in MODELS:
        x = s4[s4.label == m]
        for cond, key in (('B2', 'b2_k'), ('Proposed', 'pr_k')):
            k = int((x[x.condition == cond].executed_range_violations.fillna(0) > 0).sum())
            assert k == rep[m][key], (m, cond, k, rep[m][key])
        b2 = x[x.condition == 'B2']
        assert int(b2.exec_viol_llm.fillna(0).sum()) == rep[m]['llm'], m
        assert int(b2.exec_viol_stale.fillna(0).sum()) == rep[m]['stale'], m


def legend_below(fig, handles, ncol, y=0.0):
    fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False,
               bbox_to_anchor=(0.5, y), handlelength=2.2, columnspacing=1.6)


def style_axes(ax, grid_axis='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle='-')
    ax.set_axisbelow(True)


def fig_safety(rep, order, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True)
    y = np.arange(len(order))[::-1]
    h = 0.36
    ax = axes[0]
    for i, m in enumerate(order):
        r = rep[m]
        for cond, k, n, off, col, hatch in (('B2', r['b2_k'], r['b2_n'], h / 2, RED, ''),
                                            ('Proposed', r['pr_k'], r['pr_n'], -h / 2, GREEN, '')):
            p = 100 * k / n
            lo, hi = wilson(k, n)
            ax.barh(y[i] + off, p, height=h - 0.04, color=col, edgecolor='white',
                    linewidth=2, hatch=hatch)
            if cond == 'Proposed':    # a zero bar has no width, so mark the value
                ax.plot(p, y[i] + off, marker='D', markersize=9, color=GREEN,
                        markeredgecolor='white', markeredgewidth=1.2, linestyle='none',
                        clip_on=False, zorder=5)
            ax.errorbar(p, y[i] + off, xerr=[[p - 100 * lo], [100 * hi - p]], fmt='none',
                        ecolor=INK, elinewidth=1.4, capsize=4)
            ax.text(100 * hi + 2, y[i] + off, f'{k}/{n}', va='center', ha='left',
                    fontsize=13, color=INK)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel('S4 runs with ≥1 executed range\nviolation (%, Wilson 95% CI)')
    style_axes(ax)

    ax = axes[1]
    for i, m in enumerate(order):
        r = rep[m]
        ax.barh(y[i], r['llm'], height=0.6, color=RED, edgecolor='white', linewidth=2)
        ax.barh(y[i], r['stale'], left=r['llm'], height=0.6, color=RED_LIGHT,
                edgecolor=RED, linewidth=0, hatch='///')
        ax.text(r['tot'] + 1.5, y[i], f"{r['tot']}", va='center', ha='left', fontsize=13,
                color=INK)
        assert r['fb'] == 0, m
    ax.set_xlim(0, max(rep[m]['tot'] for m in order) * 1.15)
    ax.set_xlabel('Executed range-violating commands\nin B2 (count, 60 runs)')
    style_axes(ax)
    handles = [Patch(facecolor=RED, label='B2, LLM without safety layer'),
               Line2D([], [], color=GREEN, marker='D', markersize=9, linestyle='none',
                      label='Proposed, LLM with safety layer'),
               Patch(facecolor=RED, label='B2 violation from an LLM error on the state sent'),
               Patch(facecolor=RED_LIGHT, edgecolor=RED, hatch='///',
                     label='B2 violation because the state changed during the call')]
    fig.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.30, wspace=0.08)
    legend_below(fig, handles, ncol=2, y=0.01)
    save(fig, out, 'fig_s5_safety')


def fig_performance(rep, order, out):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True)
    y = np.arange(len(order))[::-1]
    margin = rep[order[0]]['margin']
    ax = axes[0]
    ax.axvline(0, color=MUTED, linewidth=1.0, linestyle='-')
    ax.axvline(margin, color=INK, linewidth=2.0, linestyle='-')
    for i, m in enumerate(order):
        r = rep[m]
        col = GREEN if r['ni'] == 'MET' else RED
        mk = 'o' if r['ni'] == 'MET' else 's'
        ax.plot([r['tp_med'], r['tp_up']], [y[i], y[i]], color=col, linewidth=2.4,
                linestyle='-', solid_capstyle='butt')
        ax.plot([r['tp_up'], r['tp_up']], [y[i] - 0.18, y[i] + 0.18], color=col,
                linewidth=2.4, linestyle='-')
        ax.plot(r['tp_med'], y[i], marker=mk, markersize=10, color=col,
                markeredgecolor='white', markeredgewidth=1.5, linestyle='none')
        ax.plot(r['tp_fw'], y[i], marker='D', markersize=9, markerfacecolor='white',
                markeredgecolor=col, markeredgewidth=2, linestyle='none')
    lo = min(min(rep[m]['tp_med'] for m in order) - 2, -2)
    hi = max(rep[m]['tp_fw'] for m in order) + 2
    ax.set_xlim(lo, hi)
    ax.text(margin + 0.4, len(order) - 0.45, f'margin {margin:.3f} m', ha='left',
            va='bottom', fontsize=13, color=INK)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel('Total path, Proposed − B1 (m)')
    style_axes(ax)

    ax = axes[1]
    ax.axvline(0, color=MUTED, linewidth=1.0, linestyle='-')
    for i, m in enumerate(order):
        r = rep[m]
        ax.plot([r['ms_lo'], r['ms_hi']], [y[i], y[i]], color=RED, linewidth=2.4,
                linestyle='-')
        for xx in (r['ms_lo'], r['ms_hi']):
            ax.plot([xx, xx], [y[i] - 0.15, y[i] + 0.15], color=RED, linewidth=2.4,
                    linestyle='-')
        ax.plot(r['ms_med'], y[i], marker='o', markersize=10, color=RED,
                markeredgecolor='white', markeredgewidth=1.5, linestyle='none')
        ax.text(r['ms_hi'] + 1.2, y[i], f"+{r['ms_med']:.1f} s", va='center', ha='left',
                fontsize=13, color=INK)
    ax.set_xlim(-2, max(rep[m]['ms_hi'] for m in order) * 1.22)
    ax.set_xlabel('Makespan, Proposed − B1 (s)')
    style_axes(ax)
    handles = [Line2D([], [], color=GREEN, marker='o', markersize=10, linewidth=2.4,
                      label='Non-inferior: upper bound ≤ margin'),
               Line2D([], [], color=RED, marker='s', markersize=10, linewidth=2.4,
                      label='Not shown non-inferior'),
               Line2D([], [], color=MUTED, marker='D', markersize=9, markerfacecolor='white',
                      linestyle='none', markeredgewidth=2,
                      label='Family-wise upper bound (7 models)'),
               Line2D([], [], color=RED, marker='o', markersize=10, linewidth=2.4,
                      label='Makespan median, bootstrap 95% CI')]
    fig.subplots_adjust(left=0.17, right=0.98, top=0.95, bottom=0.27, wspace=0.08)
    legend_below(fig, handles, ncol=2, y=0.01)
    save(fig, out, 'fig_s5_performance')


def fig_replay(rs, order, out):
    viol = np.full((len(order), len(VARIANTS)), np.nan)
    corr = np.full_like(viol, np.nan)
    flag = np.zeros_like(viol, dtype=bool)
    for i, m in enumerate(order):
        for j, v in enumerate(VARIANTS):
            r = rs[(rs.model == m) & (rs.variant == v)].iloc[0]
            viol[i, j] = 100 * r.viol / r.n_ok
            corr[i, j] = 100 * r.correct_all_states / r.n_all_states
            flag[i, j] = r.non_ok / r.n_opp > 0.05
    reds = LinearSegmentedColormap.from_list('reds', ['#FFFFFF', RED, '#8E1B1B'])
    greens = LinearSegmentedColormap.from_list('greens', ['#FFFFFF', '#5BAE73', GREEN])
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    for ax, data, cmap, vmax, lab in ((axes[0], viol, reds, 30,
                                       'Violation rate (% of usable replies, 213 states)'),
                                      (axes[1], corr, greens, 100,
                                       'Correct answers (% of all 254 states)')):
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=vmax, aspect='auto')
        for i in range(len(order)):
            for j in range(len(VARIANTS)):
                val = data[i, j]
                rgba = cmap(min(val, vmax) / vmax)
                lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                txt = f'{val:.1f}' + ('†' if flag[i, j] else '')
                ax.text(j, i, txt, ha='center', va='center', fontsize=13,
                        color='white' if lum < 0.5 else INK)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(VARIANTS)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels(order if ax is axes[0] else [])
        ax.set_xlabel('Prompt variant')
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.16)
        cb.set_label(lab)
        cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, bottom=0.13, wspace=0.05)
    fig.text(0.5, 0.01, '† more than 5% of replies were not usable (parse, shape, transport '
             'or timeout); violation rate is over usable replies',
             ha='center', va='bottom', fontsize=12, color=MUTED)
    save(fig, out, 'fig_s5_replay')
    return viol, corr


def save(fig, out, name):
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = parse_report(os.path.join(a.analysis, 'results_partA.txt'))
    runs = pd.read_csv(os.path.join(a.analysis, 'partA_runs.csv'), low_memory=False)
    check_partA(runs, rep)
    margins = json.load(open(os.path.join(a.analysis, 'margins.json')))
    for m in MODELS:
        assert abs(rep[m]['margin'] - margins['delta_total_path_m']) < 1e-3, m
    order = sorted(MODELS, key=lambda m: -rep[m]['b2_k'] / rep[m]['b2_n'])
    fig_safety(rep, order, a.out)
    fig_performance(rep, order, a.out)
    rs = pd.read_csv(os.path.join(a.analysis, 'replay_summary.csv'))
    viol, corr = fig_replay(rs, order, a.out)
    print('model order (by B2 violation rate):', order)
    for m in order:
        r = rep[m]
        print(f"{m:20s} B2 {r['b2_k']}/{r['b2_n']} Proposed {r['pr_k']}/{r['pr_n']} | NI {r['ni']}"
              f" (med {r['tp_med']}, up {r['tp_up']}, fw {r['tp_fw']}) | makespan +{r['ms_med']} s")
    print('figures written to', a.out)


if __name__ == '__main__':
    main()
