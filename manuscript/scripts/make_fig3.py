"""Figure 3: model development, selection and what the development grid shows.

  a      workflow: data partitioning -> training (162 graph + 18 no-graph models per setting)
         -> selection on validation AUC -> single external test
  b-d    validation AUC against external AUC for all 162 graph models (cohort split, radiomic and
         clinical inputs), coloured by GNN type, with the selected graph and no-graph models
  e-g    external AUC difference between every graph model and the no-graph model with identical
         features (all 1944 pairs), by number of neighbours and GNN type

    python manuscript/scripts/make_fig3.py   ->  manuscript/figures/fig_dev.pdf|png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[1]
sys.path.insert(0, str(PROJ))
from hnc_popgraph import config  # noqa: E402

G = config.GRAPH_RESULTS
FIG = HERE.parent / 'figures'
PFX = 'popgnn_burden_total'
TASKS = ['LR', 'DM', 'OS']
TNAME = {'LR': 'Locoregional recurrence', 'DM': 'Distant metastasis', 'OS': 'Death'}
GNN = {'gcn': ('GCN', '#1f5fa8'), 'sage': ('GraphSAGE', '#e08a1e'), 'gat': ('GAT', '#7b5ea7')}
TEAL, TEALL, INK, INK2, GREY, GREEN = '#005f6b', '#deefee', '#0b0b0b', '#4a4945', '#bdbcb6', '#2a9d6f'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': GREY, 'axes.labelcolor': INK2, 'axes.labelsize': 8, 'xtick.color': INK2, 'ytick.color': INK2,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#ecebe7',
    'grid.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
    'legend.fontsize': 7, 'font.size': 8, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})


def title(ax, letter, text):
    ax.set_title(f'{letter}   {text}', loc='left', fontsize=8.2, fontweight='bold', color=INK)


def workflow(ax):
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 22)
    stages = [
        ('Data partitioning', ['294 development patients', '5-fold CV or centre split']),
        ('Model training', ['162 graph models per setting', '18 matched no-graph models']),
        ('Model selection', ['highest validation AUC', 'best graph and no-graph model']),
        ('External test', ['137 HN1 patients', 'applied once, no tuning']),
    ]
    w, gap, x = 22.2, 3.4, 0.4
    for k, (head, lines) in enumerate(stages):
        ax.add_patch(FancyBboxPatch((x, 1.5), w, 17.5, boxstyle='round,pad=0,rounding_size=1.2',
                                    fc=TEALL, ec=TEAL, lw=0.9))
        ax.add_patch(FancyBboxPatch((x, 13.2), w, 5.8, boxstyle='round,pad=0,rounding_size=1.2',
                                    fc=TEAL, ec=TEAL, lw=0.9))
        ax.text(x + w / 2, 16.1, head, ha='center', va='center', color='white', fontsize=7.2, fontweight='bold')
        ax.text(x + w / 2, 9.6, lines[0], ha='center', va='center', color=INK, fontsize=6.5)
        ax.text(x + w / 2, 5.1, lines[1], ha='center', va='center', color=INK2, fontsize=6.2)
        if k < 3:
            ax.annotate('', xy=(x + w + gap - 0.4, 10.2), xytext=(x + w + 0.4, 10.2),
                        arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.0, mutation_scale=9))
        x += w + gap
    ax.text(0.0, 21.5, 'a   Development workflow', fontsize=8.2, fontweight='bold', color=INK, va='bottom')


def load(t, d):
    S = pd.read_csv(G / f'{PFX}_{t}_{d}.csv')
    return S, ('test_auc_fold_mean' if d == 'MATEUS_CV' else 'test_auc')


def scatter(ax, t, letter):
    S, col = load(t, 'MATEUS_COHORT')
    S = S[S.inputs == 'imaging+clinical']
    g, m = S[S.model.isin(GNN)], S[S.model == 'mlp']
    for key, (lab, c) in GNN.items():
        s = g[g.model == key]
        ax.scatter(s.val_auc, s[col], s=9, color=c, alpha=0.55, lw=0, label=lab)
    sg, sm = g.loc[g.val_auc.idxmax()], m.loc[m.val_auc.idxmax()]
    ax.scatter(sg.val_auc, sg[col], marker='*', s=120, color='white', edgecolor=INK, lw=1.0, zorder=5)
    ax.scatter(sm.val_auc, sm[col], marker='s', s=34, color=GREEN, edgecolor=INK, lw=0.6, zorder=5)
    rho = spearmanr(g.val_auc, g[col]).correlation
    lo = min(g.val_auc.min(), g[col].min()) - 0.03
    hi = max(g.val_auc.max(), g[col].max()) + 0.03
    ax.plot([lo, hi], [lo, hi], color=GREY, ls='--', lw=0.8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.text(0.04, 0.95, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes, fontsize=6.8, va='top', color=INK2)
    ax.set_xlabel('Validation AUC')
    title(ax, letter, TNAME[t])


def pairs():
    rows = []
    for t in TASKS:
        for d in ('MATEUS_CV', 'MATEUS_COHORT'):
            S, col = load(t, d)
            S = S[S.inputs.isin(['imaging', 'imaging+clinical'])]
            m = S[S.model == 'mlp'].set_index(['featset', 'fs', 'k', 'inputs'])[col]
            g = S[S.model.isin(GNN)].copy()
            g['d'] = g[col].values - np.array([m.loc[(a, b, c, e)] for a, b, c, e in zip(g.featset, g.fs, g.k, g.inputs)])
            g['task'] = t
            rows.append(g)
    D = pd.concat(rows)
    assert len(D) == 1944, len(D)
    return D


def dose(ax, D, t, letter):
    ax.axhspan(-0.05, 0.05, color='#e3efe0', zorder=0)
    ax.axhline(0, color=INK2, lw=0.8)
    for i, k in enumerate(('g5', 'g10', 'g20')):
        for j, key in enumerate(GNN):
            v = D[(D.task == t) & (D.graph_k == k) & (D.model == key)].d.values
            pos = i + (j - 1) * 0.26
            ax.boxplot(v, positions=[pos], widths=0.22, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=GNN[key][1], edgecolor=GNN[key][1], alpha=0.55, lw=0.7),
                       medianprops=dict(color=INK, lw=1.1), whiskerprops=dict(color=GNN[key][1], lw=0.7),
                       capprops=dict(color=GNN[key][1], lw=0.7))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['5', '10', '20'])
    ax.set_xlim(-0.55, 2.55); ax.set_ylim(-0.16, 0.16)
    ax.set_xlabel('Neighbours per patient')
    title(ax, letter, TNAME[t])


def main():
    fig = plt.figure(figsize=(7.4, 6.3))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.33, 1.0, 1.0], hspace=0.42, wspace=0.32,
                          left=0.10, right=0.985, top=0.975, bottom=0.11)
    workflow(fig.add_subplot(gs[0, :]))
    for i, t in enumerate(TASKS):
        ax = fig.add_subplot(gs[1, i]); scatter(ax, t, 'bcd'[i])
        if i == 0:
            ax.set_ylabel('External AUC')
    D = pairs()
    for i, t in enumerate(TASKS):
        ax = fig.add_subplot(gs[2, i]); dose(ax, D, t, 'efg'[i])
        if i == 0:
            ax.set_ylabel('AUC difference\n(graph $-$ no graph)')
    h = [Line2D([], [], marker='o', ls='', color=c, alpha=0.7, label=lab) for lab, c in GNN.values()]
    h += [Line2D([], [], marker='*', ls='', mfc='white', mec=INK, ms=10, label='Selected graph model'),
          Line2D([], [], marker='s', ls='', mfc=GREEN, mec=INK, ms=6, label='Selected no-graph model'),
          Patch(color='#e3efe0', label='Equivalence margin ($\\pm$0.05)')]
    fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.53, 0.0), fontsize=6.8, handletextpad=0.3, columnspacing=1.0)
    fig.savefig(FIG / 'fig_dev.pdf'); fig.savefig(FIG / 'fig_dev.png', dpi=300)
    print('written', FIG / 'fig_dev.pdf')


if __name__ == '__main__':
    main()
