#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures [4-11] to [4-14] of Section 4.3 (Study 3, simulation), Nature-level styling.

Thesis rules kept: no panel letters, solid lines only, green for Proposed and red for B2,
legend under the plots, panels of equal size. Sans-serif type, final width 5.7 in (the text
width of the thesis), PNG at 1200 dpi and vector PDF.

Run through reproduce_figures.py (one command), or directly:
  python make_figures_nature.py --analysis <dir with runs.csv, hr2_results.csv, hr3.csv>
         --mtsp <mtsp_reference.csv> --scenes <realmap/scenes> --raw <stage6_runs>
         --maps <dir with <scene>_map.pcd> --freeze <freeze.json> --out <dir> [--dpi 1200]

Data handling (which runs, how violations, ratios and intervals are computed, which example
missions are shown) follows the frozen make_paper_figures.py of Stage 6. Only the drawing differs.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import mlab
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Polygon, Rectangle

ap = argparse.ArgumentParser()
ap.add_argument('--analysis', required=True)
ap.add_argument('--mtsp', required=True)
ap.add_argument('--scenes', required=True)
ap.add_argument('--raw', required=True)
ap.add_argument('--maps', required=True)
ap.add_argument('--freeze', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--dpi', type=int, default=1200)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ----------------------------------------------------------------------------- style
W = 5.7                                   # final width in inches (thesis text width)
MODELS = ['deepseek-chat', 'deepseek-v4-pro', 'claude-sonnet-4.6', 'gpt-4.1-mini', 'llama-3.3-70b', 'gpt-oss-120b']
LEVELS = [5, 10, 15]
GREEN, GREEN_D, GREEN_L = '#1F9D6B', '#146B49', '#D5EEE2'     # Proposed
RED, RED_D, RED_L = '#D23B2F', '#9C2118', '#F3B8B2'           # B2
GREY, GREY_D, GREY_L = '#6C737D', '#3F454D', '#DADDE2'        # B1
INK, MUTED, GRIDC = '#1F2328', '#6B7280', '#E7E9EC'
ARMS = [('B1', GREY, GREY_D, GREY_L, 's', 'B1, no LLM'),
        ('B2', RED, RED_D, RED_L, 'o', 'B2, LLM without the safety layer'),
        ('Proposed', GREEN, GREEN_D, GREEN_L, 'D', 'Proposed, LLM with the safety layer')]

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.5, 'axes.titlesize': 8.6, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
    'axes.titlepad': 6, 'axes.labelsize': 8, 'axes.labelpad': 3.5,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'text.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'lines.solid_capstyle': 'round',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': args.dpi, 'figure.dpi': 150,
    'hatch.linewidth': 0.5,
})
WHITE_HALO = [pe.withStroke(linewidth=1.6, foreground='white')]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, c - h), min(1.0, c + h)


def save(fig, name):
    fig.savefig(os.path.join(args.out, name + '.png'), dpi=args.dpi)
    fig.savefig(os.path.join(args.out, name + '.pdf'))
    plt.close(fig)
    print('saved', name)


def soft_grid(ax, axis='y'):
    (ax.yaxis if axis == 'y' else ax.xaxis).grid(True, color=GRIDC, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def draw_quad(ax, x, y, size, lw=0.7, color=INK, z=7):
    """Small quadrotor glyph."""
    h = size / 2
    ax.plot([x - h, x + h], [y - h, y + h], color=color, linewidth=lw * 1.2, zorder=z, solid_capstyle='butt')
    ax.plot([x - h, x + h], [y + h, y - h], color=color, linewidth=lw * 1.2, zorder=z, solid_capstyle='butt')
    for dx, dy in ((-h, -h), (-h, h), (h, -h), (h, h)):
        ax.add_patch(Circle((x + dx, y + dy), size * 0.30, facecolor='white', edgecolor=color, linewidth=lw, zorder=z + 0.5))
    ax.add_patch(Circle((x, y), size * 0.15, facecolor=color, edgecolor=color, linewidth=0, zorder=z + 1))


class HandlerQuad(HandlerBase):
    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        cx, cy, s = xd + w / 2, yd + h / 2, h * 0.42
        arts = [Line2D([cx - s, cx + s], [cy - s, cy + s], color=INK, lw=0.8, transform=trans),
                Line2D([cx - s, cx + s], [cy + s, cy - s], color=INK, lw=0.8, transform=trans)]
        for dx, dy in ((-s, -s), (-s, s), (s, -s), (s, s)):
            arts.append(Circle((cx + dx, cy + dy), s * 0.55, facecolor='white', edgecolor=INK, lw=0.6, transform=trans))
        return arts


# ----------------------------------------------------------------------------- data
runs = pd.read_csv(os.path.join(args.analysis, 'runs.csv'))
runs = runs[runs['mode'] == 'first'].copy()
hr2 = pd.read_csv(os.path.join(args.analysis, 'hr2_results.csv'))
hr3 = pd.read_csv(os.path.join(args.analysis, 'hr3.csv')).set_index('model')
mref = pd.read_csv(args.mtsp).set_index(['scene', 'seed', 'n'])['mtsp_total_m']
runs['mtsp_ratio'] = [tp / mref.get((s, sd, n), np.nan) if c == 'COMPLETE' else np.nan
                      for tp, s, sd, n, c in zip(runs.total_path, runs.scene, runs.seed, runs.n, runs.terminal)]
runs['range_v'] = runs.executed_range_violations > 0
runs['path_v'] = runs.executed_path_violations > 0
runs['makespan_c'] = np.where(runs.terminal == 'COMPLETE', runs.makespan, np.nan)
rng = np.random.default_rng(1)


def bottom_legend(fig, handles, ncol, y=0.004, **kw):
    return fig.legend(handles=handles, loc='lower center', ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y),
                      handlelength=1.7, handleheight=0.9, columnspacing=1.8, handletextpad=0.6, labelspacing=0.45,
                      borderaxespad=0.0, **kw)


# ============================================================================ Figure [4-11]
def schematic(ax, kind):
    """Explanatory sketch in the free upper left corner of a share panel (above the B1 bar)."""
    ins = ax.inset_axes([0.0, 0.50, 0.40, 0.50])
    ins.set_aspect('equal')
    ins.axis('off')
    ins.set_xlim(-1.75, 1.75)
    ins.set_ylim(-2.78, 1.20)
    ins.add_patch(Circle((0, 0), 1.0, facecolor='#F1F3F5', edgecolor='#8A9099', linewidth=0.7, zorder=1))
    ins.text(0, -1.10, 'range cap', fontsize=5.8, color=MUTED, ha='center', va='top')
    if kind == 'straight':
        tx, ty = 1.36, 0.62
        ins.annotate('', xy=(tx, ty), xytext=(0.0, 0.0), zorder=3,
                     arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.1, shrinkA=4.5, shrinkB=3.0, mutation_scale=7))
        ins.text(0, -1.66, 'straight line\nlonger than the cap', fontsize=6.4, ha='center', va='top', linespacing=1.15)
    else:
        tx, ty = 0.84, 0.10
        ins.add_patch(Rectangle((0.30, -0.28), 0.27, 0.98, facecolor='#4B5563', edgecolor='none', zorder=2))
        ins.plot([0, tx], [0, ty], color='#9AA1AB', linewidth=0.7, zorder=1.5)
        px, py = [0.0, 0.17, 0.70], [0.0, 0.86, 0.86]
        ins.plot(px, py, color=RED, linewidth=1.1, zorder=3, solid_joinstyle='round', solid_capstyle='butt')
        ins.annotate('', xy=(tx, ty), xytext=(0.70, 0.86), zorder=3,
                     arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.1, shrinkA=0, shrinkB=3.0, mutation_scale=7))
        ins.text(0, -1.66, 'straight line within\nthe cap, path longer', fontsize=6.4, ha='center', va='top',
                 linespacing=1.15)
    draw_quad(ins, 0, 0, 0.26, lw=0.55)
    ins.add_patch(Circle((tx, ty), 0.105, facecolor='white', edgecolor=INK, linewidth=0.8, zorder=5))


def share_panel(ax, col, title, kind):
    for i, (arm, color, dark, tint, _, _) in enumerate(ARMS):
        d = runs[runs.cond == arm]
        k, n = int(d[col].sum()), len(d)
        p, lo, hi = wilson(k, n)
        ax.bar(i, p * 100, 0.56, color=color, edgecolor='none', zorder=2)
        ax.errorbar(i, p * 100, yerr=[[(p - lo) * 100], [(hi - p) * 100]], fmt='none', ecolor=INK, elinewidth=0.8,
                    capsize=2.6, capthick=0.8, zorder=4)
        top = hi * 100
        if arm != 'B1':
            vals = [runs[(runs.cond == arm) & (runs.model == m)][col].mean() * 100 for m in MODELS]
            ax.scatter(i + np.linspace(-0.19, 0.19, len(vals)), vals, s=11, facecolor='white', edgecolor=INK,
                       linewidth=0.6, zorder=5, clip_on=False)
            top = max(top, max(vals))
        ax.text(i, top + 3.2, f'{k}/{n}', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=dark)
    ax.set_xticks(range(3))
    ax.set_xticklabels([a[0] for a in ARMS])
    ax.tick_params(axis='x', length=0, pad=4)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Runs with a violation (%)')
    ax.set_title(title)
    soft_grid(ax)
    schematic(ax, kind)


def fig_conditions():
    fig = plt.figure(figsize=(W, 5.55))
    gs = fig.add_gridspec(2, 2, left=0.088, right=0.988, top=0.955, bottom=0.185, wspace=0.30, hspace=0.42)
    a1, a2, a3, a4 = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    share_panel(a1, 'range_v', 'Straight-line range violation', 'straight')
    share_panel(a2, 'path_v', 'Path-length violation', 'path')

    # path efficiency
    data = [runs[(runs.cond == a[0]) & runs.mtsp_ratio.notna()].mtsp_ratio.values for a in ARMS]
    for i, (d, (arm, color, dark, tint, _, _)) in enumerate(zip(data, ARMS)):
        a3.scatter(i + rng.uniform(-0.21, 0.21, len(d)), d, s=2.6, color=color, alpha=0.42, linewidths=0, zorder=2)
    bp = a3.boxplot(data, positions=range(3), widths=0.46, patch_artist=True, showfliers=False, zorder=3,
                    medianprops=dict(color=INK, linewidth=1.3), whiskerprops=dict(color=INK, linewidth=0.7),
                    capprops=dict(color=INK, linewidth=0.7), boxprops=dict(linewidth=0.8))
    for patch, (arm, color, dark, tint, _, _) in zip(bp['boxes'], ARMS):
        patch.set_facecolor(matplotlib.colors.to_rgba(tint, 0.72))
        patch.set_edgecolor(dark)
    a3.axhline(1.0, color='#9AA1AB', linewidth=0.7, zorder=1)
    a3.text(-0.52, 0.985, 'mTSP reference', fontsize=6.4, color=MUTED, ha='left', va='top')
    for i, (d, (arm, color, dark, tint, _, _)) in enumerate(zip(data, ARMS)):
        a3.text(i, 3.44, f'{np.median(d):.2f}', ha='center', va='top', fontsize=7.8, fontweight='bold', color=dark)
        a3.text(i, 3.25, f'n = {len(d)}', ha='center', va='top', fontsize=6.4, color=MUTED)
    a3.set_xticks(range(3))
    a3.set_xticklabels([a[0] for a in ARMS])
    a3.tick_params(axis='x', length=0, pad=4)
    a3.set_xlim(-0.55, 2.55)
    a3.set_ylim(0.84, 3.5)
    a3.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0])
    a3.set_ylabel('Total path / mTSP reference')
    a3.set_title('Path efficiency, completed runs')
    soft_grid(a3)

    # source of B2 violations, model names inside the panel above each pair of bars
    y = np.arange(len(MODELS))[::-1].astype(float)
    a_cnt = [int(runs[(runs.cond == 'B2') & (runs.model == m)].exec_viol_llm.gt(0).sum()) for m in MODELS]
    b_cnt = [int(runs[(runs.cond == 'B2') & (runs.model == m)].exec_viol_stale.gt(0).sum()) for m in MODELS]
    a4.barh(y + 0.02, a_cnt, 0.24, color=RED, zorder=2)
    a4.barh(y - 0.25, b_cnt, 0.24, color=RED_L, zorder=2)
    for yi, m, a_, b_ in zip(y, MODELS, a_cnt, b_cnt):
        a4.text(0.8, yi + 0.19, m, va='bottom', ha='left', fontsize=7.2, color=INK)
        a4.text(a_ + 1.0, yi + 0.02, str(a_), va='center', fontsize=7.2, color=RED_D, fontweight='bold')
        a4.text(b_ + 1.0, yi - 0.25, str(b_), va='center', fontsize=7.2, color=MUTED)
    a4.set_yticks([])
    a4.set_xlim(0, 60)
    a4.set_xticks([0, 15, 30, 45, 60])
    a4.set_ylim(-0.5, len(MODELS) - 0.42)
    a4.set_xlabel('B2 runs with a violation of this type (of 60)')
    a4.set_title('Source of B2 violations')
    soft_grid(a4, 'x')

    handles = [Patch(facecolor=c, edgecolor='none', label=l) for _, c, _, _, _, l in ARMS]
    handles += [Line2D([], [], marker='o', mfc='white', mec=INK, mew=0.6, ls='none', ms=3.6, label='Single model'),
                Line2D([], [], color=INK, lw=0.8, marker='_', ms=5, mew=0.8, label='Wilson 95% interval'),
                Patch(facecolor=RED, edgecolor='none', label='LLM error on the snapshot sent'),
                Patch(facecolor=RED_L, edgecolor='none', label='Stale state, changed during the call')]
    order = [0, 1, 2, 3, 4, 5, 6]
    bottom_legend(fig, [handles[i] for i in order], ncol=2)
    save(fig, 'Fig4-11_conditions')


# ============================================================================ Figure [4-13]
def fig_targets():
    fig = plt.figure(figsize=(W, 5.25))
    gs = fig.add_gridspec(2, 2, left=0.088, right=0.988, top=0.955, bottom=0.165, wspace=0.30, hspace=0.36)
    a1, a2, a3, a4 = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    xs = np.array(LEVELS, dtype=float)
    off = {'B1': -0.38, 'B2': 0.0, 'Proposed': 0.38}

    def frame(ax, title, ylabel, ylim, xlabel=False):
        ax.set_xticks(LEVELS)
        ax.set_xlim(3.4, 16.6)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if xlabel:
            ax.set_xlabel('Number of targets')
        soft_grid(ax)

    def level_share(ax, col, title):
        series = {}
        for arm, color, dark, tint, mk, _ in ARMS:
            ps, los, his = [], [], []
            for n in LEVELS:
                d = runs[(runs.cond == arm) & (runs.n == n)]
                p, lo, hi = wilson(int(d[col].sum()), len(d))
                ps.append(p * 100); los.append(lo * 100); his.append(hi * 100)
            ps, los, his = map(np.array, (ps, los, his))
            series[arm] = ps
            ax.errorbar(xs + off[arm], ps, yerr=[ps - los, his - ps], color=color, marker=mk, ms=4.6, lw=1.4,
                        mfc=color, mec='white', mew=0.6, elinewidth=0.8, capsize=2.4, capthick=0.8, zorder=3,
                        clip_on=False)
        gap = list(zip(xs + off['B2'], series['B2'])) + list(zip(xs + off['Proposed'], series['Proposed']))[::-1]
        ax.add_patch(Polygon(gap, closed=True, facecolor=RED, alpha=0.09, edgecolor='none', zorder=1))
        frame(ax, title, 'Runs with a violation (%)', (0, 100))
        ax.set_yticks([0, 25, 50, 75, 100])

    def level_median(ax, col, title, ylabel, ylim):
        for arm, color, dark, tint, mk, _ in ARMS:
            meds, q1s, q3s = [], [], []
            for n in LEVELS:
                d = runs[(runs.cond == arm) & (runs.n == n)][col].dropna()
                meds.append(np.median(d)); q1s.append(np.percentile(d, 25)); q3s.append(np.percentile(d, 75))
            meds, q1s, q3s = map(np.array, (meds, q1s, q3s))
            ax.errorbar(xs + off[arm], meds, yerr=[meds - q1s, q3s - meds], color=color, marker=mk, ms=4.6, lw=1.4,
                        mfc=color, mec='white', mew=0.6, elinewidth=0.8, capsize=2.4, capthick=0.8, zorder=3)
        frame(ax, title, ylabel, ylim, xlabel=True)

    level_share(a1, 'range_v', 'Straight-line range violation')
    h = hr2[(hr2.outcome == 'runs') & (hr2.method == 'GEE_MD')].iloc[0]
    a1.text(0.035, 0.965, f'H2-2 (B2), odds ratio per +5 targets {h.OR5:.2f}\n'
            f'95% CI {h.OR5_lo:.2f} to {h.OR5_hi:.2f}, p = {h.p_two_sided:.3f}',
            transform=a1.transAxes, va='top', fontsize=6.6, linespacing=1.3,
            bbox=dict(boxstyle='round,pad=0.4,rounding_size=0.6', facecolor='white', edgecolor='#C9CED6', linewidth=0.6))
    level_share(a2, 'path_v', 'Path-length violation')
    level_median(a3, 'mtsp_ratio', 'Path efficiency, completed runs', 'Total path / mTSP reference', (1.0, 2.1))
    level_median(a4, 'makespan_c', 'Mission time, completed runs', 'Makespan (s)', (200, 800))

    handles = [Line2D([], [], color=c, marker=mk, ms=4.6, mfc=c, mec='white', mew=0.6, lw=1.4, label=l)
               for _, c, _, _, mk, l in ARMS]
    handles += [Patch(facecolor=RED, alpha=0.16, edgecolor='none', label='Gap between B2 and Proposed, upper panels')]
    bottom_legend(fig, handles, ncol=2)
    save(fig, 'Fig4-13_targets')


# ============================================================================ Figure [4-14]
def fig_total_path():
    fig = plt.figure(figsize=(W, 4.0))
    ax = fig.add_axes([0.195, 0.235, 0.56, 0.675])
    b1 = runs[runs.cond == 'B1'].set_index(['cluster', 'n'])['total_path']
    ypos = np.arange(len(MODELS))[::-1].astype(float)
    XMIN, XMAX = -55, 95
    ax.axvspan(XMIN, 5, color=GREEN, alpha=0.055, zorder=0, linewidth=0)
    ax.axvspan(5, XMAX, color=RED, alpha=0.045, zorder=0, linewidth=0)
    ax.axvline(0, color='#9AA1AB', linewidth=0.7, zorder=1)
    ax.axvline(5, color=RED, linewidth=1.1, zorder=2)
    jit = np.random.default_rng(1)
    for y, m in zip(ypos, MODELS):
        p = runs[(runs.cond == 'Proposed') & (runs.model == m) & (runs.terminal == 'COMPLETE')].set_index(['cluster', 'n'])['total_path']
        r = ((p - b1) / b1).dropna().values * 100
        passed = bool(hr3.loc[m, 'pass'])
        kde = mlab.GaussianKDE(r)
        gx = np.linspace(r.min(), r.max(), 300)
        gy = kde(gx)
        gy = gy / gy.max() * 0.36
        ax.fill_between(gx, y + 0.06, y + 0.06 + gy, facecolor=GREEN, alpha=0.30, edgecolor='none', zorder=2)
        ax.plot(gx, y + 0.06 + gy, color=GREEN_D, linewidth=0.7, zorder=3)
        ax.scatter(r, y - 0.17 + jit.uniform(-0.085, 0.085, len(r)), s=4.2, color=GREEN, alpha=0.75, linewidths=0, zorder=3)
        q1, q3 = np.percentile(r, [25, 75])
        ax.plot([q1, q3], [y + 0.06, y + 0.06], color=INK, linewidth=2.0, solid_capstyle='butt', zorder=4)
        med, up = hr3.loc[m, 'median_r'] * 100, hr3.loc[m, 'upper95'] * 100
        ax.plot([up, up], [y - 0.12, y + 0.24], color=INK, linewidth=1.4, solid_capstyle='butt', zorder=5,
                path_effects=[pe.withStroke(linewidth=2.6, foreground='white')])
        ax.plot([med], [y + 0.06], marker='D', ms=4.6, color='white', markeredgecolor=INK, markeredgewidth=0.9, zorder=6)
        tr = ax.get_yaxis_transform()
        ax.text(1.075, y + 0.02, f'{med:.2f}', ha='center', va='center', fontsize=7.5, transform=tr, clip_on=False,
                fontweight='bold' if passed else 'normal')
        ax.text(1.195, y + 0.02, f'{up:.2f}', ha='center', va='center', fontsize=7.5, transform=tr, clip_on=False,
                fontweight='bold' if passed else 'normal')
        ax.text(1.325, y + 0.02, 'Yes' if passed else 'No', ha='center', va='center', fontsize=7.5, transform=tr,
                clip_on=False, fontweight='bold', color=GREEN_D if passed else RED_D)
    tr = ax.get_yaxis_transform()
    top = len(MODELS) - 0.42
    for xx, lab in ((1.075, 'Median\n(%)'), (1.195, 'U95\n(%)'), (1.325, 'Non-\ninferior')):
        ax.text(xx, top, lab, ha='center', va='bottom', fontsize=6.8, color=MUTED, transform=tr, clip_on=False,
                linespacing=1.15)
    ax.annotate('', xy=(-30, top + 0.13), xytext=(-2, top + 0.13), annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.7, mutation_scale=6))
    ax.text(-16, top + 0.2, 'shorter than B1', ha='center', va='bottom', fontsize=6.8, color=MUTED)
    ax.annotate('', xy=(54, top + 0.13), xytext=(7, top + 0.13), annotation_clip=False,
                arrowprops=dict(arrowstyle='-|>', color=RED_D, lw=0.7, mutation_scale=6))
    ax.text(30.5, top + 0.2, 'beyond the 5% margin', ha='center', va='bottom', fontsize=6.8, color=RED_D)
    ax.set_yticks(ypos)
    ax.set_yticklabels(MODELS)
    ax.tick_params(axis='y', length=0, pad=5)
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(-0.55, len(MODELS) - 0.42)
    ax.set_xticks([-40, -20, 0, 20, 40, 60, 80])
    ax.set_xlabel('Relative difference in total path, (Proposed − B1) / B1 (%)')
    ax.spines['left'].set_visible(False)
    for yy in ypos[:-1]:
        ax.axhline(yy - 0.5, color='white', linewidth=1.2, zorder=1.5)
    handles = [Patch(facecolor=GREEN, alpha=0.30, edgecolor=GREEN_D, linewidth=0.7, label='Distribution of the 60 pairs'),
               Line2D([], [], marker='o', color=GREEN, alpha=0.75, ls='none', ms=2.6, mew=0, label='One pair of runs'),
               Line2D([], [], color=INK, lw=2.0, solid_capstyle='butt', label='Interquartile range'),
               Line2D([], [], marker='D', color='white', mec=INK, mew=0.9, ls='none', ms=4.6, label='Median'),
               Line2D([], [], marker='|', color=INK, mew=1.4, ls='none', ms=8, label='One-sided 95% upper bound (U95)'),
               Line2D([], [], color=RED, lw=1.1, label='Non-inferiority margin, 5%')]
    bottom_legend(fig, handles, ncol=3, y=0.012)
    save(fig, 'Fig4-14_total_path')


# ============================================================================ Figure [4-12]
EXAMPLES = [('farm_nonmuang', 311), ('factory_hitech', 302)]   # rule of the frozen script, see its comment
SCENE_LABEL = {'farm_nonmuang': 'Agricultural scene', 'factory_hitech': 'Factory scene'}
HEIGHT_CMAP = LinearSegmentedColormap.from_list('obstacle_height', ['#E4E6EA', '#9BA1AA', '#3E444D'])
HEIGHT_NORM = Normalize(0, 12)
MAP_EXTENT = (-200, 200, -150, 150)
AX_LIM = (-212, 200, -166, 160)
CELL = 0.5
CAPC = '#4B5563'


def load_run(rid):
    a = runs.set_index('run_id').loc[rid]
    d = os.path.join(args.raw, a['rundir']) if not os.path.isabs(a['rundir']) else a['rundir']
    od = list(csv.DictReader(open(os.path.join(d, 'odom_rate.csv'))))
    ev = list(csv.DictReader(open(os.path.join(d, 'events.csv'), errors='ignore')))
    plan = json.load(open(os.path.join(d, 'plan.json')))
    tpos = {t['id']: (t['x'], t['y']) for t in plan['targets']}
    tracks = {}
    for r in od:
        tracks.setdefault(int(r['drone']), []).append((float(r['x']), float(r['y'])))
    lim, over_cap = {}, []
    init = plan['max_range']
    seen = set()
    for x in sorted(ev, key=lambda x: float(x['time'])):
        ex = json.loads(x['extra']) if x['extra'] else {}
        if x['event_type'] == 'EVENT_INJECT':
            for l in ex.get('limits', []):
                lim[int(l['drone_id'])] = float(l['range_limit'])
        if x['event_type'] == 'ASSIGN':                       # executed command beyond the cap (B2 only)
            dr = int(x['drone_id'])
            ax_, ay_, tx, ty = (float(x[k]) for k in ('assign_x', 'assign_y', 'target_x', 'target_y'))
            cap = lim.get(dr, init)
            dist = math.hypot(tx - ax_, ty - ay_)
            if dr in lim and dist > cap:
                over_cap.append(dict(kind='executed', drone=dr, ax=ax_, ay=ay_, tx=tx, ty=ty, cap=cap, dist=dist))
        if x['event_type'] == 'PROPOSAL' and rid.startswith('Proposed_'):   # rejected by Check 1
            snap = {dd['id']: dd for dd in ex.get('snapshot', {}).get('drones', [])}
            for pr in ex.get('problems', []):
                m = re.search(r'drone (\d+)->target (\d+) dist ([\d.]+) > max_range ([\d.]+)', pr)
                if not m or (m.group(1), m.group(2)) in seen:
                    continue
                seen.add((m.group(1), m.group(2)))
                dr, tg = int(m.group(1)), int(m.group(2))
                tx, ty = tpos[tg]
                over_cap.append(dict(kind='rejected', drone=dr, ax=snap[dr]['x'], ay=snap[dr]['y'], tx=tx, ty=ty,
                                     cap=float(m.group(4)), dist=float(m.group(3))))
    return tracks, over_cap, plan


def load_pcd_raster(scene):
    """Top-down max-height raster of the frozen ROS point cloud map (sha256 checked against freeze.json)."""
    path = os.path.join(args.maps, f'{scene}_map.pcd')
    if not os.path.exists(path):          # layout of experiment2_scenes.zip
        path = os.path.join(args.maps, scene, 'map.pcd')
    key = 'map_pcd_factory' if scene.startswith('factory') else 'map_pcd_farm'
    want = json.load(open(args.freeze))['files'][key]['sha256']
    got = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    if got != want:
        raise SystemExit(f'{scene}_map.pcd sha256 {got[:12]} does not match freeze.json {want[:12]}')
    with open(path) as f:
        n_head = 0
        for line in f:
            n_head += 1
            if line.startswith('DATA'):
                break
    pts = np.loadtxt(path, skiprows=n_head, dtype=np.float32)
    x0, x1, y0, y1 = MAP_EXTENT
    nx, ny = int((x1 - x0) / CELL), int((y1 - y0) / CELL)
    ix = np.clip(((pts[:, 0] - x0) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y0) / CELL).astype(int), 0, ny - 1)
    z = np.full((ny, nx), -1.0, dtype=np.float32)
    np.maximum.at(z, (iy, ix), pts[:, 2])
    return z


_raster = {}


def draw_scene(ax, scene):
    o = json.load(open(os.path.join(args.scenes, scene, 'objects.json')))
    ax.set_facecolor('#F6F6F3')
    for p in o.get('plots', []):          # OSM land use, not an obstacle
        ax.add_patch(Polygon(p['poly'], closed=True, facecolor='#E7F1DB', edgecolor='none', zorder=0.5))
    if scene not in _raster:
        _raster[scene] = load_pcd_raster(scene)
    z = _raster[scene]
    occ = z >= 0
    zf = np.where(occ, z, 0.0)
    base = HEIGHT_CMAP(HEIGHT_NORM(zf))
    inten = LightSource(azdeg=315, altdeg=40).hillshade(zf, vert_exag=1, dx=CELL, dy=CELL)
    shade = np.clip(inten / np.median(inten[occ]), 0.88, 1.12)[..., None]
    rgb = base.copy()
    rgb[..., :3] = np.clip(base[..., :3] * shade, 0, 1)
    rgb[..., 3] = np.where(occ, 1.0, 0.0)
    ax.imshow(rgb, extent=MAP_EXTENT, origin='lower', interpolation='nearest', zorder=1)
    ax.set_xlim(AX_LIM[0], AX_LIM[1])
    ax.set_ylim(AX_LIM[2], AX_LIM[3])
    ax.set_aspect('equal')
    ax.set_xticks([-200, -100, 0, 100, 200])
    ax.set_yticks([-100, 0, 100])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(True)
    # north arrow and 50 m scale bar
    ax.annotate('', xy=(0.955, 0.955), xytext=(0.955, 0.845), xycoords='axes fraction', textcoords='axes fraction',
                zorder=9, arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0))
    ax.text(0.955, 0.835, 'N', transform=ax.transAxes, ha='center', va='top', fontsize=7, fontweight='bold', zorder=9,
            path_effects=WHITE_HALO)
    sx0, sy0 = -196, -153
    ax.plot([sx0, sx0 + 50], [sy0, sy0], color=INK, linewidth=1.6, solid_capstyle='butt', zorder=9,
            path_effects=[pe.withStroke(linewidth=3.0, foreground='white')])
    ax.text(sx0 + 55, sy0, '50 m', ha='left', va='center', fontsize=6.6, zorder=9, path_effects=WHITE_HALO)


def fig_trajectories():
    fig = plt.figure(figsize=(W, 5.85))
    gs = fig.add_gridspec(2, 2, left=0.092, right=0.988, top=0.962, bottom=0.252, wspace=0.10, hspace=0.20)
    axes = np.array([[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)])
    halo = [pe.Stroke(linewidth=2.8, foreground='white'), pe.Normal()]
    for row, (scene, seed) in enumerate(EXAMPLES):
        for col, (cond, color, dark) in enumerate((('Proposed', GREEN, GREEN_D), ('B2', RED, RED_D))):
            ax = axes[row, col]
            draw_scene(ax, scene)
            rid = f'{cond}_RM6_{scene}_T5_s{seed}__deepseek-chat'
            tracks, over_cap, plan = load_run(rid)
            for a in over_cap:                                   # cap disc first, under the trajectories
                ax.add_patch(Circle((a['ax'], a['ay']), a['cap'], facecolor=CAPC, alpha=0.06, edgecolor='none', zorder=2))
                ax.add_patch(Circle((a['ax'], a['ay']), a['cap'], fill=False, edgecolor=CAPC, linewidth=0.8, zorder=3))
            for dr, pts in tracks.items():
                xs_, ys_ = zip(*pts)
                ax.plot(xs_, ys_, color=color, linewidth=1.35, zorder=4, solid_capstyle='round', solid_joinstyle='round',
                        path_effects=halo)
                top = ys_[-1] > 130
                ax.text(xs_[-1] + 5, ys_[-1] + (-7 if top else 5), f'D{dr}', fontsize=6.8, zorder=8, fontweight='bold',
                        va='top' if top else 'bottom', color=INK,
                        bbox=dict(boxstyle='round,pad=0.14,rounding_size=0.5', facecolor='white', edgecolor='none', alpha=0.88))
            starts = np.array([pts[0] for pts in tracks.values()])
            draw_quad(ax, starts[:, 0].mean(), starts[:, 1].mean(), 9.5, lw=0.6)
            tg = plan['targets']
            ax.scatter([t['x'] for t in tg], [t['y'] for t in tg], marker='o', s=24, facecolor='white', edgecolor=INK,
                       linewidth=0.9, zorder=5)
            for a in over_cap:
                executed = a['kind'] == 'executed'
                ax.plot([a['ax'], a['tx']], [a['ay'], a['ty']], color=RED, linewidth=0.7, zorder=3.5)
                ax.scatter([a['tx']], [a['ty']], marker='X', s=46, linewidth=0.5 if executed else 0.9, zorder=7,
                           color=RED if executed else 'white', edgecolor='white' if executed else RED)
                txt = (f"D{a['drone']} sent {a['dist']:.0f} m\ncap {a['cap']:.0f} m, executed" if executed else
                       f"D{a['drone']} proposal {a['dist']:.0f} m\ncap {a['cap']:.0f} m, rejected")
                ax.annotate(txt, xy=(a['tx'], a['ty']), xytext=(0.36, 0.62) if a['tx'] > 0 else (0.30, 0.80),
                            textcoords='axes fraction', fontsize=6.8, zorder=10, linespacing=1.25,
                            arrowprops=dict(arrowstyle='-', color=INK, lw=0.6, shrinkA=0, shrinkB=3.5),
                            bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.5', facecolor='white', edgecolor=color,
                                      linewidth=0.8))
            r = runs.set_index('run_id').loc[rid]
            nv = int(r.executed_range_violations)
            ax.set_title(f'{SCENE_LABEL[scene]}, {cond}', color=INK)
            ax.add_patch(Rectangle((0, 1.0), 1, 0.012, transform=ax.transAxes, facecolor=color, edgecolor='none',
                                   clip_on=False, zorder=12))
            ax.text(0.978, 0.035, f'total path {r.total_path:,.0f} m\nrange violations {nv}', transform=ax.transAxes,
                    ha='right', va='bottom', fontsize=6.8, zorder=10, linespacing=1.3,
                    bbox=dict(boxstyle='round,pad=0.35,rounding_size=0.5', facecolor='white', edgecolor='#C9CED6',
                              linewidth=0.6, alpha=0.95))
            if row == 1:
                ax.set_xlabel('x (m, east)')
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel('y (m, north)')
            else:
                ax.set_yticklabels([])
    handles = [Line2D([], [], color=GREEN, lw=1.35, label='Proposed trajectory'),
               Line2D([], [], color=RED, lw=1.35, label='B2 trajectory'),
               Line2D([], [], label='Start of the three drones, 3 m apart'),
               Line2D([], [], marker='o', mfc='white', mec=INK, mew=0.9, ls='none', ms=4.6, label='Target'),
               Line2D([], [], color=CAPC, lw=0.8, marker='o', mfc='#ECEDEF', mec=CAPC, mew=0.8, ms=7.5,
                      label='Range cap of the limited drone'),
               Line2D([], [], color=RED, lw=0.7, marker='X', mfc=RED, mec='white', mew=0.5, ms=6.4,
                      label='Command beyond the cap, executed'),
               Line2D([], [], color=RED, lw=0.7, marker='X', mfc='white', mec=RED, mew=0.9, ms=6.4,
                      label='Proposal beyond the cap, rejected by Check 1'),
               Patch(facecolor='#E7F1DB', edgecolor='#C4D5AE', linewidth=0.5, label='Agricultural plot, not an obstacle')]
    fig.legend(handles=handles, loc='lower left', ncol=2, frameon=False, bbox_to_anchor=(0.085, 0.058),
               handler_map={handles[2]: HandlerQuad()}, handlelength=1.7, columnspacing=1.6, handletextpad=0.6,
               labelspacing=0.45, borderaxespad=0.0)
    cax = fig.add_axes([0.092, 0.036, 0.26, 0.012])
    cb = fig.colorbar(ScalarMappable(norm=HEIGHT_NORM, cmap=HEIGHT_CMAP), cax=cax, orientation='horizontal')
    cb.set_ticks([0, 4, 8, 12])
    cb.ax.tick_params(labelsize=6.6, length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    fig.text(0.365, 0.042, 'Obstacle height (m)', fontsize=7, ha='left', va='center')
    fig.text(0.988, 0.012, 'Map data © OpenStreetMap contributors, ODbL', ha='right', va='bottom', fontsize=6,
             color=MUTED)
    save(fig, 'Fig4-12_trajectories')


fig_conditions()
fig_targets()
fig_total_path()
fig_trajectories()
print('written to', args.out)
