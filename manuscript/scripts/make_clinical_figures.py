"""
Clinically oriented figures and tables added in the second revision, computed from the saved predictions (no retraining).

  Fig. 3  forest plot of the paired graph-minus-no-graph AUC difference with the equivalence margin
  Fig. 4  external AUC of every graph configuration (162 per setting) against the selected model and the CNN
  Fig. 5  calibration on HN1 and observed event rate in low/intermediate/high risk groups, graph vs no-graph
  Table   risk groups (cut-offs = tertiles of the predicted risk of the validation patients) and agreement
          between the graph and no-graph model

    python manuscript/scripts/make_clinical_figures.py
Writes  manuscript/figures/fig_{forest,grid,risk}.pdf|png, manuscript/tables/table_risk.tex, tables/numbers_clinical.tex
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
MS = HERE.parent
PROJ = MS.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(PROJ / 'scripts'))
from hnc_popgraph import config  # noqa: E402
from hnc_popgraph.benchmark import CNN_AUC  # noqa: E402

G = config.GRAPH_RESULTS
REV = G.parent / 'revision'
FIG, TAB = MS / 'figures', MS / 'tables'
PFX = 'popgnn_burden_total'
GRAPH = ('gcn', 'sage', 'gat')
TASKS, DESIGNS, INPUTS = ['LR', 'DM', 'OS'], ['MATEUS_CV', 'MATEUS_COHORT'], ['imaging', 'imaging+clinical']
TLONG = {'LR': 'Locoregional recurrence', 'DM': 'Distant metastasis', 'OS': 'Overall survival'}
TSHORT = {'LR': 'LR, 2 years', 'DM': 'DM, 2 years', 'OS': 'Death, 4 years'}
DNAME = {'MATEUS_CV': '5-fold CV', 'MATEUS_COHORT': 'Cohort split'}
INAME = {'imaging': 'Imaging', 'imaging+clinical': 'Imaging + clinical', 'clinical': 'Clinical only'}
BLUE, GREEN, RED, GREY, INK, INK2 = '#2a78d6', '#1baf7a', '#e34948', '#c9c8c2', '#0b0b0b', '#52514e'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': GREY, 'axes.labelcolor': INK2, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
    'axes.labelsize': 8.5, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 7.5,
    'font.size': 8.5, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
NUM = {}


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def tex(v, d=2):
    s = f'{v:+.{d}f}' if d == 3 else f'{v:.{d}f}'
    return s.replace('-', '$-$')


# ── Fig. 3: forest plot of graph minus no-graph ─────────────────────────────────────────────────
def fig_forest():
    E = pd.read_csv(REV / 'equivalence.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    order = [(d, i) for d in DESIGNS for i in INPUTS + ['clinical']]
    labels = [f'{DNAME[d]}: {INAME[i]}' for d, i in order]
    for ax, t in zip(axes, TASKS):
        ax.axvspan(-0.05, 0.05, color='#e8f1e4', zorder=0)
        ax.axvline(0, color=INK2, lw=0.8)
        for j, (d, i) in enumerate(order):
            r = E[(E.task == t) & (E.design == d) & (E.inputs == i)].iloc[0]
            y = len(order) - 1 - j
            c = BLUE if r.equivalent else RED
            ax.plot([r.ci90_lo, r.ci90_hi], [y, y], color=c, lw=1.4)
            ax.scatter(r.delta, y, s=22, color=c if r.equivalent else 'white', edgecolor=c, zorder=3, lw=1.2)
        ax.set_xlim(-0.12, 0.16)
        ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15]); ax.set_xticklabels(['$-$0.10', '', '0', '', '0.10', ''])
        ax.set_title(TLONG[t])
        ax.set_xlabel('AUC, graph $-$ no graph')
        ax.text(0.02, 0.995, '$\\leftarrow$ no graph better', transform=ax.transAxes, fontsize=6.3, color=INK2, va='top')
        ax.text(0.98, 0.995, 'graph better $\\rightarrow$', transform=ax.transAxes, fontsize=6.3, color=INK2, va='top', ha='right')
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels[::-1], fontsize=7)
    axes[0].set_ylim(-0.7, len(order) - 0.1)
    h = [Line2D([], [], color=BLUE, marker='o', label='Equivalent (90% CI inside $\\pm$0.05)'),
         Line2D([], [], color=RED, marker='o', mfc='white', label='Not shown equivalent (CI too wide)'),
         plt.Rectangle((0, 0), 1, 1, color='#e8f1e4', label='Equivalence margin $\\pm$0.05')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'fig_forest')


# ── Fig. 4: external AUC over the whole graph grid ───────────────────────────────────────────────
def fig_grid():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, t in zip(axes, TASKS):
        for j, (d, i) in enumerate([(d, i) for d in DESIGNS for i in INPUTS]):
            S = pd.read_csv(G / f'{PFX}_{t}_{d}.csv')
            col = 'test_auc_fold_mean' if d == 'MATEUS_CV' else 'test_auc'
            gs = S[(S.inputs == i) & S.model.isin(GRAPH)]
            ms = S[(S.inputs == i) & (S.model == 'mlp')]
            x = gs[col].values
            ax.boxplot(x, positions=[j], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#d3e4f7', edgecolor=BLUE, lw=0.8), medianprops=dict(color=BLUE, lw=1.4),
                       whiskerprops=dict(color=BLUE, lw=0.8), capprops=dict(color=BLUE, lw=0.8))
            ax.scatter(j + rng.uniform(-0.18, 0.18, len(x)), x, s=2.5, color=BLUE, alpha=0.35, zorder=2)
            ax.scatter(j + 0.33, ms[col].median(), marker='s', s=20, color=GREEN, zorder=4)
            sel = gs.loc[gs.val_auc.idxmax(), col]
            ax.scatter(j, sel, marker='o', s=34, facecolor='white', edgecolor=INK, lw=1.2, zorder=5)
            ax.plot([j - 0.3, j + 0.3], [CNN_AUC[(d, i)][t]] * 2, color=RED, lw=1.6, zorder=4)
        ax.axhline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['CV\nImg', 'CV\nImg+Cl', 'Cohort\nImg', 'Cohort\nImg+Cl'], fontsize=6.8)
        ax.set_title(TLONG[t])
        ax.set_ylim(0.25, 1.0)
    axes[0].set_ylabel('External AUC (HN1)')
    h = [plt.Rectangle((0, 0), 1, 1, facecolor='#d3e4f7', edgecolor=BLUE, label='All 162 graph configurations'),
         Line2D([], [], marker='o', ls='', mfc='white', mec=INK, label='Graph model chosen on validation'),
         Line2D([], [], marker='s', ls='', color=GREEN, label='No-graph median (18 configurations)'),
         Line2D([], [], color=RED, lw=1.6, label='Published CNN')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'fig_grid')


# ── Fig. 5 and risk table: calibration and risk groups, cohort split, imaging + clinical ─────────
def selected(t, family):
    R = pd.read_csv(G / f'{PFX}_{t}_MATEUS_COHORT.csv')
    S = R[R.inputs == 'imaging+clinical']
    S = S[S.model.isin(GRAPH)] if family == 'graph' else S[S.model == 'mlp']
    return S.loc[S.val_auc.idxmax(), 'config']


def preds(t, cfg):
    P = pd.read_csv(G / f'{PFX}_pred_{t}_MATEUS_COHORT.csv.gz')
    P = P[P.config == cfg]
    return P[P.split == 'val'], P[P.split == 'test'].set_index('patient_id')


def risk_groups():
    rows, curves = [], {}
    for t in TASKS:
        out = {}
        for fam in ('graph', 'mlp'):
            v, te = preds(t, selected(t, fam))
            cut = np.quantile(v.prob, [1 / 3, 2 / 3])
            te = te.assign(group=np.digitize(te.prob, cut))
            out[fam] = te
        g, m = out['graph'], out['mlp'].loc[out['graph'].index]
        curves[t] = (g, m)
        agree = (g.group == m.group).mean()
        rho = spearmanr(g.prob, m.prob).correlation
        for fam, te in (('graph', g), ('mlp', m)):
            r = dict(task=t, model=fam, agree=agree, rho=rho)
            for k, nm in enumerate(('low', 'mid', 'high')):
                s = te[te.group == k]
                r[f'{nm}_n'], r[f'{nm}_e'] = len(s), int(s.label.sum())
            r['n'], r['e'] = len(te), int(te.label.sum())
            rows.append(r)
        NUM[f'agree{t}'] = f'{100 * agree:.0f}'
        NUM[f'rho{t}'] = f'{rho:.2f}'
        gh, gl = g[g.group == 2], g[g.group == 0]
        NUM[f'hiRate{t}'] = f'{100 * gh.label.mean():.0f}' if len(gh) else '--'
        NUM[f'loRate{t}'] = f'{100 * gl.label.mean():.0f}' if len(gl) else '--'
    D = pd.DataFrame(rows)
    D.to_csv(REV / 'risk_groups.csv', index=False)
    NUM['agreeMin'] = f"{100 * D.agree.min():.0f}"; NUM['agreeMax'] = f"{100 * D.agree.max():.0f}"
    NUM['rhoMin'] = f"{D.rho.min():.2f}"; NUM['rhoMax'] = f"{D.rho.max():.2f}"

    # table
    def cell(n, e):
        return f'{e}/{n} ({100 * e / n:.0f}\\%)' if n else '0/0'
    body = []
    for t in TASKS:
        body.append(f'\\grouprow{{6}}{{{TLONG[t]} ({TSHORT[t].split(", ")[1]})}}')
        for fam, nm in (('graph', 'Graph (GNN)'), ('mlp', 'No graph (MLP)')):
            r = D[(D.task == t) & (D.model == fam)].iloc[0]
            ag = f"{100 * r.agree:.0f}\\% / {r.rho:.2f}" if fam == 'graph' else ''
            body.append(f"{nm} & {cell(r.low_n, r.low_e)} & {cell(r.mid_n, r.mid_e)} & {cell(r.high_n, r.high_e)} & {cell(r.n, r.e)} & {ag} \\\\")
    T = r"""% Risk groups on HN1 (make_clinical_figures.py). Cut-offs: tertiles of the predicted risk of the validation patients.
\begin{table}[!tp]
\centering
\begin{widetab}
\caption{Observed events in the HN1 test patients assigned to low, intermediate and high predicted risk by the graph model and by the same network without the graph (cohort split, imaging and clinical inputs)}\label{tab:risk}
\tabsetup
\begin{tabularx}{\linewidth}{Q{2.6cm} P{2.0cm} P{2.0cm} P{2.0cm} P{2.0cm} C}
\toprule
 & \multicolumn{3}{c}{\tabh{Predicted risk group}} & & \\
\cmidrule(lr){2-4}
\tabh{Model} & \tabh{Low} & \tabh{Intermediate} & \tabh{High} & \tabh{All} & \tabh{Same group / $\rho$}$^{a}$ \\
\midrule
""" + '\n'.join(body) + r"""
\botrule
\end{tabularx}
\tabnote{Risk groups were defined by the tertiles of the predicted risk of the validation patients (HMR and CHUM) and applied unchanged to HN1, so no test outcome was used. Cells give events / patients (\%). $^{a}$Share of HN1 patients placed in the same risk group by the two models, and Spearman correlation $\rho$ between their predicted risks.}
\end{widetab}
\end{table}
"""
    (TAB / 'table_risk.tex').write_text(T)

    # figure: top row calibration, bottom row risk groups
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.0))
    for k, t in enumerate(TASKS):
        g, m = curves[t]
        ax = axes[0, k]
        ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=0.8)
        for te, c, mk, lab in ((g, BLUE, 'o', 'Graph (GNN)'), (m, GREEN, 's', 'No graph (MLP)')):
            q = pd.qcut(te.prob.rank(method='first'), 4, labels=False)
            pr, ob = te.prob.groupby(q).mean(), te.label.groupby(q).mean()
            ax.plot(pr, ob, color=c, marker=mk, ms=4, lw=1.2, label=lab)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(TLONG[t])
        ax.set_xlabel('Predicted risk'); ax.set_ylabel('Observed event rate' if k == 0 else '')
        ax = axes[1, k]
        w = 0.36
        for off, (te, c, lab) in zip((-w / 2, w / 2), ((g, BLUE, 'Graph (GNN)'), (m, GREEN, 'No graph (MLP)'))):
            rates = [te[te.group == j].label.mean() if (te.group == j).any() else 0 for j in range(3)]
            ns = [(te.group == j).sum() for j in range(3)]
            bars = ax.bar(np.arange(3) + off, rates, w, color=c, alpha=0.85, label=lab)
            for b, n in zip(bars, ns):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f'{n}', ha='center', fontsize=6, color=INK2)
        ax.axhline(g.label.mean(), color=INK2, ls=':', lw=0.9)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Low', 'Intermediate', 'High'])
        ax.set_ylim(0, max(0.75, ax.get_ylim()[1]))
        ax.set_xlabel('Predicted risk group'); ax.set_ylabel('Observed event rate' if k == 0 else '')
        ax.text(0.02, 0.97, f'same group: {100 * (g.group == m.group).mean():.0f}%', transform=ax.transAxes, fontsize=6.8, va='top')
    for a, l in zip(axes.ravel(), 'abcdef'):
        a.text(-0.16, 1.06, l, transform=a.transAxes, fontsize=10, fontweight='bold')
    h = [Line2D([], [], color=BLUE, marker='o', label='Graph (GNN)'), Line2D([], [], color=GREEN, marker='s', label='No graph (MLP)'),
         Line2D([], [], color=GREY, ls='--', label='Perfect calibration'), Line2D([], [], color=INK2, ls=':', label='Overall event rate')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.2)
    save(fig, 'fig_risk')
    print(D.round(2).to_string(index=False))


if __name__ == '__main__':
    fig_forest(); fig_grid(); risk_groups()
    (TAB / 'numbers_clinical.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(NUM.items())))
    print(NUM)
