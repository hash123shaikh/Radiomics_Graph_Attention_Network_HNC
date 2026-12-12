"""
Results figures and the risk-group table, computed from the saved predictions (no retraining).

  fig_forest       graph-minus-no-graph difference in external AUC, with the +/-0.05 equivalence margin
  fig_riskgroups   observed event rate in the low, intermediate and high predicted-risk groups (HN1)
  fig_calibration  calibration of the predicted risks on HN1
  fig_compare      external AUC of the graph model next to the no-graph model, conventional machine
                   learning, the published CNN, tumour volume alone and clinical variables alone
  fig_grid         external AUC of every graph configuration (supplementary figure)
  table_risk.tex   risk groups (cut-offs = tertiles of the predicted risk of the validation patients)

    python manuscript/scripts/make_clinical_figures.py
Writes  manuscript/figures/fig_*.pdf|png, manuscript/tables/table_risk.tex, tables/numbers_clinical.tex
"""
import re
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
TLONG = {'LR': 'Locoregional recurrence', 'DM': 'Distant metastasis', 'OS': 'Death'}
TTAB = {'LR': 'Locoregional recurrence within 2 years', 'DM': 'Distant metastasis within 2 years', 'OS': 'Death within 4 years'}
DNAME = {'MATEUS_CV': '5-fold CV', 'MATEUS_COHORT': 'Cohort split'}
INAME = {'imaging': 'radiomics', 'imaging+clinical': 'radiomics + clinical', 'clinical': 'clinical only'}
BLUE, GREEN, ORANGE, RED, PURPLE, GREY, INK, INK2 = '#1f5fa8', '#2a9d6f', '#e08a1e', '#c8413c', '#7b5ea7', '#bdbcb6', '#0b0b0b', '#4a4945'
GROUPC = ['#9ecae1', '#4292c6', '#08519c']
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': GREY, 'axes.labelcolor': INK2, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
    'axes.labelsize': 8.5, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e9e8e4', 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 7.5,
    'font.size': 8.5, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
NUM = {}


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def panel_letters(axes, x=None, y=None):
    """Prefix each panel title with its letter, left-aligned (avoids overlap with long titles)."""
    for a, l in zip(np.ravel(axes), 'abcdefghi'):
        t = a.get_title()
        a.set_title('')
        a.set_title(f'{l}   {t}', loc='left', fontsize=8.3, fontweight='bold')


# ── Forest plot: graph minus no-graph ────────────────────────────────────────────────────────────
def fig_forest():
    E = pd.read_csv(REV / 'equivalence.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
    order = [(d, i) for d in DESIGNS for i in INPUTS + ['clinical']]
    labels = [f'{DNAME[d]}, {INAME[i]}' for d, i in order]
    for ax, t in zip(axes, TASKS):
        ax.axvspan(-0.05, 0.05, color='#e3efe0', zorder=0)
        ax.axvline(0, color=INK2, lw=0.8)
        n_eq = 0
        for j, (d, i) in enumerate(order):
            r = E[(E.task == t) & (E.design == d) & (E.inputs == i)].iloc[0]
            y = len(order) - 1 - j
            c = BLUE if r.equivalent else ORANGE
            n_eq += bool(r.equivalent)
            ax.plot([r.ci90_lo, r.ci90_hi], [y, y], color=c, lw=1.6, solid_capstyle='round')
            ax.scatter(r.delta, y, s=26, color=c if r.equivalent else 'white', edgecolor=c, zorder=3, lw=1.3)
        ax.axhline(2.5, color=GREY, lw=0.6, ls='-')
        ax.set_xlim(-0.12, 0.16)
        ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15]); ax.set_xticklabels(['$-$0.1', '', '0', '', '0.1', ''], fontsize=7)
        ax.set_title(TLONG[t], fontsize=8.5)
        ax.text(0.5, 0.015, f'equivalent in {n_eq} of 6', transform=ax.transAxes, ha='center', va='bottom', fontsize=6.8, color=BLUE, fontweight='bold')
        ax.set_xlabel('Difference in AUC\n(graph $-$ no graph)', fontsize=7.8)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(labels[::-1], fontsize=7)
    axes[0].set_ylim(-1.0, len(order) - 0.3)
    for ax in axes:
        ax.text(-0.115, len(order) - 0.45, 'favours\nno graph', fontsize=5.8, color=INK2, va='top')
        ax.text(0.155, len(order) - 0.45, 'favours\ngraph', fontsize=5.8, color=INK2, va='top', ha='right')
    panel_letters(axes, x=-0.05, y=1.16)
    h = [Line2D([], [], color=BLUE, marker='o', label='Equivalent: 90% CI within $\\pm$0.05'),
         Line2D([], [], color=ORANGE, marker='o', mfc='white', label='Equivalence not shown: CI too wide'),
         plt.Rectangle((0, 0), 1, 1, color='#e3efe0', label='Equivalence margin ($\\pm$0.05 AUC)')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'fig_forest')


# ── Supplementary: external AUC over the whole graph grid ───────────────────────────────────────
def fig_grid():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    for ax, t in zip(axes, TASKS):
        for j, (d, i) in enumerate([(d, i) for d in DESIGNS for i in INPUTS]):
            S = pd.read_csv(G / f'{PFX}_{t}_{d}.csv')
            col = 'test_auc_fold_mean' if d == 'MATEUS_CV' else 'test_auc'
            gs = S[(S.inputs == i) & S.model.isin(GRAPH)]
            ms = S[(S.inputs == i) & (S.model == 'mlp')]
            ax.boxplot(gs[col].values, positions=[j], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#d6e4f2', edgecolor=BLUE, lw=0.8), medianprops=dict(color=BLUE, lw=1.4),
                       whiskerprops=dict(color=BLUE, lw=0.8), capprops=dict(color=BLUE, lw=0.8))
            ax.scatter(j + 0.33, ms[col].median(), marker='s', s=20, color=GREEN, zorder=4)
            ax.scatter(j, gs.loc[gs.val_auc.idxmax(), col], marker='o', s=34, facecolor='white', edgecolor=INK, lw=1.2, zorder=5)
            ax.plot([j - 0.3, j + 0.3], [CNN_AUC[(d, i)][t]] * 2, color=RED, lw=1.6, zorder=4)
        ax.axhline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['CV\nradiomics', 'CV\n+ clinical', 'Split\nradiomics', 'Split\n+ clinical'], fontsize=6.6)
        ax.set_title(TLONG[t], fontsize=8.5)
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel('External AUC')
    h = [plt.Rectangle((0, 0), 1, 1, facecolor='#d6e4f2', edgecolor=BLUE, label='162 graph configurations'),
         Line2D([], [], marker='o', ls='', mfc='white', mec=INK, label='Configuration selected on validation'),
         Line2D([], [], marker='s', ls='', color=GREEN, label='No-graph models (median)'),
         Line2D([], [], color=RED, lw=1.6, label='Published CNN')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'fig_grid')


# ── Comparison of all models ─────────────────────────────────────────────────────────────────────
def parse_table_main():
    """Graph, no-graph, conventional and CNN AUCs from tables/table_main.tex (imaging + clinical rows)."""
    out = {}
    tex = (TAB / 'table_main.tex').read_text()
    blocks = re.split(r'\\grouprow\{\d+\}\{', tex)[1:]
    num = r'(\d\.\d\d)'
    for t, blk in zip(TASKS, blocks):
        rows = [l for l in blk.splitlines() if l.strip().endswith('\\\\') and '&' in l]
        for d, row in (('MATEUS_CV', rows[1]), ('MATEUS_COHORT', rows[3])):
            c = [x.strip() for x in row.rstrip('\\ ').split('&')]
            def first(s):
                return float(re.search(num, s).group(1))
            def ci(s):
                m = re.search(r'[\[(](\d\.\d\d)[,\u2013-]+\s*(\d\.\d\d)[\])]', s.replace('--', '-'))
                return (float(m.group(1)), float(m.group(2))) if m else (np.nan, np.nan)
            out[(t, d)] = {'cnn': first(c[2]), 'graph': (first(c[3]), *ci(c[3])), 'mlp': (first(c[4]), *ci(c[4])),
                           'cls': (first(c[5]), *ci(c[5]))}
    return out


def macros():
    m = {}
    for f in ('numbers_revision.tex',):
        for k, v in re.findall(r'\\newcommand\{\\(\w+)\}\{([^}]*)\}', (TAB / f).read_text()):
            m[k] = v
    return m


def fig_compare():
    T, M = parse_table_main(), macros()
    models = [('graph', 'Graph model (GNN)', BLUE, 'o'), ('mlp', 'Same network, no graph', GREEN, 's'),
              ('cls', 'Conventional ML (LR / RF)', PURPLE, 'D'), ('cnn', 'Published CNN', RED, '^'),
              ('vol', 'Tumour volume alone', ORANGE, 'v'), ('clin', 'Clinical variables alone', INK2, 'P')]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.2), sharey=True)
    for ax, t in zip(axes, TASKS):
        for y, (key, lab, c, mk) in enumerate(models[::-1]):
            for d, off, filled in (('MATEUS_COHORT', 0.13, True), ('MATEUS_CV', -0.13, False)):
                r = T[(t, d)]
                dd = 'Coh' if d == 'MATEUS_COHORT' else 'CV'
                if key in ('graph', 'mlp', 'cls'):
                    v, lo, hi = r[key]
                elif key == 'cnn':
                    v, lo, hi = r['cnn'], np.nan, np.nan
                elif key == 'vol':
                    v, lo, hi = float(M[f'blW{t}{dd}Vol']), np.nan, np.nan
                else:
                    v, lo, hi = float(M[f'blW{t}{dd}Clin']), np.nan, np.nan
                if filled and not np.isnan(lo):
                    ax.plot([lo, hi], [y + off] * 2, color=c, lw=1.1, alpha=0.8)
                ax.scatter(v, y + off, marker=mk, s=28, color=c if filled else 'white', edgecolor=c, lw=1.2, zorder=3)
        ax.axvline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xlim(0.3, 1.0)
        ax.set_title(TLONG[t], fontsize=8.5)
        ax.set_xlabel('External AUC')
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([m[1] for m in models[::-1]], fontsize=7.2)
    panel_letters(axes, x=-0.05, y=1.04)
    h = [Line2D([], [], marker='o', ls='-', color=INK2, label='Cohort split (with 95% CI where available)'),
         Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='5-fold cross-validation (mean)')]
    fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
    save(fig, 'fig_compare')


# ── Risk groups and calibration: cohort split, imaging + clinical ────────────────────────────────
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
            out[fam] = te.assign(group=np.digitize(te.prob, cut))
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

    def cell(n, e):
        return f'{e}/{n} ({100 * e / n:.0f})' if n else '0/0'
    body = []
    for t in TASKS:
        body.append(f'\\grouprow{{6}}{{{TTAB[t]}}}')
        for fam, nm in (('graph', 'Graph model (GNN)'), ('mlp', 'No-graph model (MLP)')):
            r = D[(D.task == t) & (D.model == fam)].iloc[0]
            ag = f"\\multirow{{2}}{{*}}{{{100 * r.agree:.0f} / {r.rho:.2f}}}" if fam == 'graph' else ''
            body.append(f"\\sub{{{nm}}} & {cell(r.low_n, r.low_e)} & {cell(r.mid_n, r.mid_e)} & {cell(r.high_n, r.high_e)} & {cell(r.n, r.e)} & {ag} \\\\")
    T = r"""% Risk groups on HN1 (make_clinical_figures.py). Cut-offs: tertiles of the predicted risk of the validation patients.
\begin{table}[!tp]
\centering
\begin{widetab}
\caption{Observed outcomes of the external test patients in the low-, intermediate- and high-risk groups assigned by the graph model and by the identical network without the graph}\label{tab:risk}
\tabsetup
\begin{tabularx}{\linewidth}{J P{2.0cm} P{2.0cm} P{2.0cm} P{2.0cm} P{1.9cm}}
\toprule
\rowcolor{tabhead} & \multicolumn{3}{c}{\color{white}\tabh{Predicted risk group}} & & \\
\rowcolor{tabhead}\color{white}\tabh{Model} & \color{white}\tabh{Low} & \color{white}\tabh{Intermediate} & \color{white}\tabh{High} & \color{white}\tabh{All} & \color{white}\tabh{Agreement}$^{a}$ \\
\midrule
""" + '\n'.join(body) + r"""
\botrule
\end{tabularx}
\tabnote{Cells give events / patients (\%). Cohort split with radiomic and clinical inputs. The risk groups were defined by the tertiles of the predicted risk of the validation patients and applied unchanged to the external test cohort, so no test outcome was used. $^{a}$Percentage of test patients placed in the same risk group by the two models / Spearman correlation between their predicted risks.}
\end{widetab}
\end{table}
"""
    (TAB / 'table_risk.tex').write_text(T)

    # risk-group figure
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, t in zip(axes, TASKS):
        g, m = curves[t]
        w = 0.38
        for off, (te, c, lab) in zip((-w / 2, w / 2), ((g, BLUE, 'Graph model (GNN)'), (m, GREEN, 'No-graph model (MLP)'))):
            rates = [100 * te[te.group == j].label.mean() if (te.group == j).any() else 0 for j in range(3)]
            ns = [(te.group == j).sum() for j in range(3)]
            es = [int(te[te.group == j].label.sum()) for j in range(3)]
            bars = ax.bar(np.arange(3) + off, rates, w, color=c, label=lab)
            for b, n, e, rt in zip(bars, ns, es, rates):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f'{rt:.0f}%', ha='center', fontsize=6.4, color=INK)
                ax.text(b.get_x() + b.get_width() / 2, -7.5, f'{e}/{n}', ha='center', fontsize=5.6, color=INK2)
        ax.axhline(100 * g.label.mean(), color=INK2, ls=':', lw=0.9)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Low', 'Intermediate', 'High'])
        ax.tick_params(axis='x', pad=11)
        ax.set_ylim(0, 80)
        ax.set_title(TLONG[t], fontsize=8.5)
        ax.set_xlabel('Predicted risk group')
        ax.text(0.03, 0.96, f'same group: {100 * (g.group == m.group).mean():.0f}% of patients', transform=ax.transAxes, fontsize=6.4, va='top', color=INK2)
    axes[0].set_ylabel('Patients with the event (%)')
    panel_letters(axes, x=-0.08, y=1.06)
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE, label='Graph model (GNN)'), plt.Rectangle((0, 0), 1, 1, color=GREEN, label='Same network without graph (MLP)'),
         Line2D([], [], color=INK2, ls=':', label='Event rate in the whole test cohort')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.8)
    save(fig, 'fig_riskgroups')

    # calibration figure
    M = macros()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    for ax, t in zip(axes, TASKS):
        g, m = curves[t]
        ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=0.9)
        for te, c, mk in ((g, BLUE, 'o'), (m, GREEN, 's')):
            q = pd.qcut(te.prob.rank(method='first'), 4, labels=False)
            pr, ob = te.prob.groupby(q).mean(), te.label.groupby(q).mean()
            ax.plot(100 * pr, 100 * ob, color=c, marker=mk, ms=4.5, lw=1.3)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.plot([0, 100], [0, 100], color=GREY, ls='--', lw=0.9)
        ax.set_aspect('equal')
        ax.set_title(TLONG[t], fontsize=8.5)
        ax.set_xlabel('Predicted risk (%)')
        ax.text(0.04, 0.95, f"slope {M[f'cal{t}Slope']}", transform=ax.transAxes, fontsize=6.6, va='top', color=BLUE)
    axes[0].set_ylabel('Observed event rate (%)')
    panel_letters(axes, x=-0.16, y=1.06)
    h = [Line2D([], [], color=BLUE, marker='o', label='Graph model (GNN)'), Line2D([], [], color=GREEN, marker='s', label='Same network without graph (MLP)'),
         Line2D([], [], color=GREY, ls='--', label='Perfect calibration')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save(fig, 'fig_calibration')
    print(D.round(2).to_string(index=False))


if __name__ == '__main__':
    fig_forest(); fig_grid(); risk_groups(); fig_compare()
    (TAB / 'numbers_clinical.tex').write_text(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in sorted(NUM.items())))
    print(NUM)
