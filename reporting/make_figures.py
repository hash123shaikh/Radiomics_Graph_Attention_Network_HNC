"""Draw every figure of the study from the saved results (no retraining).

    python reporting/make_figures.py            all figures
    python reporting/make_figures.py --no-ct    skip Figure 1 (needs the DICOM data in data/)

Writes figures/<name>.png (300 dpi) and figures/<name>.pdf:
  fig1_region_of_interest     CT with the primary and nodal GTVs (whole-tumour region of interest)
  fig2_method_overview        method diagram (drawn in LaTeX: figures/fig2_method_overview/, see README)
  fig3_graph_vs_no_graph      AUC difference graph minus no-graph model, with the +-0.05 equivalence margin
  fig4_risk_groups            event rates in low / intermediate / high predicted risk groups
  fig5_calibration            observed against predicted risk
  fig6_model_comparison       external AUC of all models (graph, no graph, conventional ML, CNN, baselines)
  fig7_graph_configurations   all 162 graph models: validation vs external AUC; graph effect by neighbours
  fig8_when_graph_helps       when patient links help: graph statistics, real and published graphs, dose-response
  figS1_matched_pairs         graph minus no-graph model for all 1944 matched configurations
  figS2_seed_robustness       external AUC after retraining with new random seeds
  figS3_all_configurations    external AUC of all graph models per setting
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

import common as C

BLUE, GREEN, ORANGE, RED, PURPLE = '#1f5fa8', '#2a9d6f', '#e08a1e', '#c8413c', '#7b5ea7'
GREY, INK, INK2, BAND = '#bdbcb6', '#0b0b0b', '#4a4945', '#e3efe0'
GNN = {'gcn': ('GCN', BLUE), 'sage': ('GraphSAGE', ORANGE), 'gat': ('GAT', PURPLE)}
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': GREY, 'axes.labelcolor': INK2, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
    'axes.labelsize': 8.5, 'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.grid': True, 'axes.axisbelow': True, 'grid.color': '#e9e8e4', 'grid.linewidth': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'legend.fontsize': 7.5,
    'font.size': 8.5, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})


def save(fig, name, tight=True):
    C.FIGURES.mkdir(exist_ok=True)
    kw = dict(bbox_inches='tight', pad_inches=0.03) if tight else {}
    fig.savefig(C.FIGURES / f'{name}.pdf', **kw)
    fig.savefig(C.FIGURES / f'{name}.png', dpi=300, **kw)
    plt.close(fig)
    print('written', C.FIGURES / f'{name}.png')


def letters(axes, size=8.3):
    """Prefix each panel title with its letter, left-aligned."""
    for a, l in zip(np.ravel(axes), 'abcdefghi'):
        t = a.get_title()
        a.set_title('')
        a.set_title(f'{l}   {t}', loc='left', fontsize=size, fontweight='bold')


# ── Figure 1 ────────────────────────────────────────────────────────────────────────────────────
def fig1_region_of_interest():
    import pydicom
    import SimpleITK as sitk
    from hnc_popgraph.data.delineations import nodal_map, whole_tumour_mask
    from hnc_popgraph.data.loader import HNSCCDataLoader, rtstruct_mask_by_coordinates
    B = pd.read_csv(C.config.TUMOUR_BURDEN_CSV, index_col=0)
    nm = nodal_map()
    picks = []
    for coh, pref in (('HNPET', ~B.index.str.startswith('HN1')), ('MAASTRO', B.index.str.startswith('HN1'))):
        x = B[pref & (B.n_nodal_gtv >= 1)]
        x = x[(x.vol_primary > 10000) & (x.vol_nodal > 5000)]
        x = x.iloc[(x.vol_nodal / x.vol_total - 0.45).abs().argsort()]
        picks.append((coh, x.index[0]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, (coh, pid) in zip(axes, picks):
        L = HNSCCDataLoader(coh)
        ct, tot = whole_tumour_mask(coh, pid, nm.get(pid, []))
        rs = pydicom.dcmread(str(L._find_rtstruct(pid, L._patient_dir(pid))))
        prim = rtstruct_mask_by_coordinates(rs, ['GTV-1'] if coh == 'MAASTRO' else list(L.roi_map[str(pid)]), ct)
        a, t = sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(tot)
        nod = (t > 0) & (prim == 0)
        both = np.minimum(nod.sum((1, 2)), prim.sum((1, 2)))
        z = int(np.argmax(both)) if both.max() > 0 else int(np.argmax(nod.sum((1, 2))))
        ys, xs = np.where(t[z] > 0)
        cy, cx, h = int(ys.mean()), int(xs.mean()), 110
        sl = (slice(max(cy - h, 0), cy + h), slice(max(cx - h, 0), cx + h))
        ax.imshow(np.clip(a[z][sl], -160, 240), cmap='gray', interpolation='bilinear')
        for msk, col in ((prim[z][sl], '#eb6834'), (nod[z][sl].astype(float), '#2a78d6')):
            if msk.any():
                ax.contourf(msk, levels=[0.5, 1.5], colors=[col], alpha=0.35)
                ax.contour(msk, levels=[0.5], colors=[col], linewidths=1.3)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        b = B.loc[pid]
        ax.set_title(f"{'Canadian centre' if coh == 'HNPET' else 'MAASTRO'}: primary {b.vol_primary / 1000:.0f} cm$^3$, "
                     f"nodal {b.vol_nodal / 1000:.0f} cm$^3$", fontsize=7.6)
    fig.legend(handles=[Patch(color='#eb6834', alpha=0.6, label='Primary GTV'),
                        Patch(color='#2a78d6', alpha=0.6, label='Nodal GTV (part of the whole-tumour region)')],
               loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))
    for ax, l in zip(axes, 'ab'):
        ax.text(-0.04, 1.02, l, transform=ax.transAxes, fontsize=9, weight='bold', ha='right')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, 'fig1_region_of_interest')


# ── Figure 3 ────────────────────────────────────────────────────────────────────────────────────
def fig3_graph_vs_no_graph():
    E = pd.read_csv(C.EV / 'equivalence.csv')
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.1), sharey=True)
    order = [(d, i) for d in C.DESIGNS for i in C.INPUTS + ['clinical']]
    for ax, t in zip(axes, C.TASKS):
        ax.axvspan(-0.05, 0.05, color=BAND, zorder=0)
        ax.axvline(0, color=INK2, lw=0.8)
        n_eq = 0
        for j, (d, i) in enumerate(order):
            r = E[(E.task == t) & (E.design == d) & (E.inputs == i)].iloc[0]
            y, c = len(order) - 1 - j, (BLUE if r.equivalent else ORANGE)
            n_eq += bool(r.equivalent)
            ax.plot([r.ci90_lo, r.ci90_hi], [y, y], color=c, lw=1.6, solid_capstyle='round')
            ax.scatter(r.delta, y, s=26, color=c if r.equivalent else 'white', edgecolor=c, zorder=3, lw=1.3)
        ax.axhline(2.5, color=GREY, lw=0.6)
        ax.set_xlim(-0.12, 0.16)
        ax.set_xticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15]); ax.set_xticklabels(['$-$0.1', '', '0', '', '0.1', ''], fontsize=7)
        ax.set_title(C.TNAME[t], fontsize=8.5)
        ax.text(0.5, 0.015, f'equivalent in {n_eq} of 6', transform=ax.transAxes, ha='center', va='bottom',
                fontsize=6.8, color=BLUE, fontweight='bold')
        ax.set_xlabel('Difference in AUC\n(graph $-$ no graph)', fontsize=7.8)
        ax.text(-0.115, len(order) - 0.45, 'favours\nno graph', fontsize=5.8, color=INK2, va='top')
        ax.text(0.155, len(order) - 0.45, 'favours\ngraph', fontsize=5.8, color=INK2, va='top', ha='right')
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([f'{C.DNAME[d]}, {C.INAME[i]}' for d, i in order][::-1], fontsize=7)
    axes[0].set_ylim(-1.0, len(order) - 0.3)
    letters(axes)
    h = [Line2D([], [], color=BLUE, marker='o', label='Equivalent: 90% CI within $\\pm$0.05'),
         Line2D([], [], color=ORANGE, marker='o', mfc='white', label='Equivalence not shown: CI too wide'),
         Patch(color=BAND, label='Equivalence margin ($\\pm$0.05 AUC)')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'fig3_graph_vs_no_graph')


# ── Figures 4 and 5 ─────────────────────────────────────────────────────────────────────────────
def fig4_risk_groups(curves):
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), sharey=True)
    for ax, t in zip(axes, C.TASKS):
        g, m = curves[t]
        w = 0.38
        for off, (te, c) in zip((-w / 2, w / 2), ((g, BLUE), (m, GREEN))):
            rates = [100 * te[te.group == j].label.mean() if (te.group == j).any() else 0 for j in range(3)]
            ns = [(te.group == j).sum() for j in range(3)]
            es = [int(te[te.group == j].label.sum()) for j in range(3)]
            for b, n, e, rt in zip(ax.bar(np.arange(3) + off, rates, w, color=c), ns, es, rates):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f'{rt:.0f}%', ha='center', fontsize=6.4, color=INK)
                ax.text(b.get_x() + b.get_width() / 2, -7.5, f'{e}/{n}', ha='center', fontsize=5.6, color=INK2)
        ax.axhline(100 * g.label.mean(), color=INK2, ls=':', lw=0.9)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Low', 'Intermediate', 'High'])
        ax.tick_params(axis='x', pad=11)
        ax.set_ylim(0, 80)
        ax.set_title(C.TNAME[t], fontsize=8.5)
        ax.set_xlabel('Predicted risk group')
        ax.text(0.03, 0.96, f'same group: {100 * (g.group == m.group).mean():.0f}% of patients',
                transform=ax.transAxes, fontsize=6.4, va='top', color=INK2)
    axes[0].set_ylabel('Patients with the event (%)')
    letters(axes)
    h = [Patch(color=BLUE, label='Graph model (GNN)'), Patch(color=GREEN, label='Same network without graph (MLP)'),
         Line2D([], [], color=INK2, ls=':', label='Event rate in the whole test cohort')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.8)
    save(fig, 'fig4_risk_groups')


def fig5_calibration(curves):
    cal = pd.read_csv(C.EV / 'calibration.csv').set_index('task')
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    for ax, t in zip(axes, C.TASKS):
        g, m = curves[t]
        for te, c, mk in ((g, BLUE, 'o'), (m, GREEN, 's')):
            q = pd.qcut(te.prob.rank(method='first'), 4, labels=False)
            ax.plot(100 * te.prob.groupby(q).mean(), 100 * te.label.groupby(q).mean(), color=c, marker=mk, ms=4.5, lw=1.3)
        ax.plot([0, 100], [0, 100], color=GREY, ls='--', lw=0.9)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect('equal')
        ax.set_title(C.TNAME[t], fontsize=8.5)
        ax.set_xlabel('Predicted risk (%)')
        ax.text(0.04, 0.95, f"slope {cal.loc[t, 'cal_slope']:.2f}", transform=ax.transAxes, fontsize=6.6, va='top', color=BLUE)
    axes[0].set_ylabel('Observed event rate (%)')
    letters(axes)
    h = [Line2D([], [], color=BLUE, marker='o', label='Graph model (GNN)'),
         Line2D([], [], color=GREEN, marker='s', label='Same network without graph (MLP)'),
         Line2D([], [], color=GREY, ls='--', label='Perfect calibration')]
    fig.legend(handles=h, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.0)
    save(fig, 'fig5_calibration')


# ── Figure 6 ────────────────────────────────────────────────────────────────────────────────────
def fig6_model_comparison(F, CV):
    B = C.simple_baselines()
    models = [('graph', 'Graph model (GNN)', BLUE, 'o'), ('mlp', 'Same network, no graph', GREEN, 's'),
              ('cls', 'Conventional ML (LR / RF)', PURPLE, 'D'), ('cnn', 'Published CNN', RED, '^'),
              ('vol', 'Tumour volume alone', ORANGE, 'v'), ('clin', 'Clinical variables alone', INK2, 'P')]
    inp = 'imaging+clinical'

    def value(key, t, d):
        if key in ('graph', 'mlp'):
            r = F[(F.task == t) & (F.design == d) & (F.inputs == inp) & (F.family == key)].iloc[0]
        elif key == 'cls':
            r = CV[(CV.task == t) & (CV.design == d) & (CV.inputs == inp)].iloc[0]
        elif key == 'cnn':
            return C.CNN_AUC[(d, inp)][t], np.nan, np.nan
        else:
            name = 'GTV volume' if key == 'vol' else 'clinical (extended)'
            return B[(B.task == t) & (B.design == d) & (B.model == name)].external_auc.iloc[0], np.nan, np.nan
        return (r.ours, r.ci_lo, r.ci_hi) if d == 'MATEUS_COHORT' else (r.ours, np.nan, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.2), sharey=True)
    for ax, t in zip(axes, C.TASKS):
        for y, (key, lab, c, mk) in enumerate(models[::-1]):
            for d, off, filled in (('MATEUS_COHORT', 0.13, True), ('MATEUS_CV', -0.13, False)):
                v, lo, hi = value(key, t, d)
                if filled and not np.isnan(lo):
                    ax.plot([lo, hi], [y + off] * 2, color=c, lw=1.1, alpha=0.8)
                ax.scatter(v, y + off, marker=mk, s=28, color=c if filled else 'white', edgecolor=c, lw=1.2, zorder=3)
        ax.axvline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xlim(0.3, 1.0)
        ax.set_title(C.TNAME[t], fontsize=8.5)
        ax.set_xlabel('External AUC')
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([m[1] for m in models[::-1]], fontsize=7.2)
    letters(axes)
    h = [Line2D([], [], marker='o', ls='-', color=INK2, label='Cohort split (with 95% CI where available)'),
         Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, label='5-fold cross-validation (mean)')]
    fig.legend(handles=h, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
    save(fig, 'fig6_model_comparison')


# ── Figure 7 ────────────────────────────────────────────────────────────────────────────────────
def fig7_graph_configurations(D):
    with plt.rc_context({'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'font.size': 9.5}):
        fig = plt.figure(figsize=(9.6, 7.0))
        gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.30, left=0.085, right=0.99, top=0.95, bottom=0.12)
        for i, t in enumerate(C.TASKS):
            ax = fig.add_subplot(gs[0, i])
            S, col = C.grid_results(t, 'MATEUS_COHORT')
            S = S[S.inputs == 'imaging+clinical']
            g, m = S[S.model.isin(C.GRAPH)], S[S.model == 'mlp']
            for key, (lab, c) in GNN.items():
                s = g[g.model == key]
                ax.scatter(s.val_auc, s[col], s=16, color=c, alpha=0.6, lw=0)
            sg, sm = g.loc[g.val_auc.idxmax()], m.loc[m.val_auc.idxmax()]
            ax.scatter(sg.val_auc, sg[col], marker='*', s=190, color='white', edgecolor=INK, lw=1.0, zorder=5)
            ax.scatter(sm.val_auc, sm[col], marker='s', s=55, color=GREEN, edgecolor=INK, lw=0.6, zorder=5)
            lo = min(g.val_auc.min(), g[col].min()) - 0.03
            hi = max(g.val_auc.max(), g[col].max()) + 0.03
            ax.plot([lo, hi], [lo, hi], color=GREY, ls='--', lw=0.8)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
            ax.text(0.04, 0.95, f'Spearman $\\rho$ = {spearmanr(g.val_auc, g[col]).correlation:.2f}',
                    transform=ax.transAxes, fontsize=9, va='top', color=INK2)
            ax.set_xlabel('Validation AUC')
            ax.set_title(f"{'abc'[i]}   {C.TNAME[t]}", loc='left', fontsize=10.5, fontweight='bold')
            if i == 0:
                ax.set_ylabel('External AUC')
        for i, t in enumerate(C.TASKS):
            ax = fig.add_subplot(gs[1, i])
            ax.axhspan(-0.05, 0.05, color=BAND, zorder=0)
            ax.axhline(0, color=INK2, lw=0.8)
            for a, k in enumerate(('g5', 'g10', 'g20')):
                for j, key in enumerate(GNN):
                    v = D[(D.task == t) & (D.graph_k == k) & (D.model == key)].d_test.values
                    c = GNN[key][1]
                    ax.boxplot(v, positions=[a + (j - 1) * 0.26], widths=0.22, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=c, edgecolor=c, alpha=0.55, lw=0.7), medianprops=dict(color=INK, lw=1.1),
                               whiskerprops=dict(color=c, lw=0.7), capprops=dict(color=c, lw=0.7))
            ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['5', '10', '20'])
            ax.set_xlim(-0.55, 2.55); ax.set_ylim(-0.09, 0.09)
            ax.set_xlabel('Neighbours per patient')
            ax.set_title(f"{'def'[i]}   {C.TNAME[t]}", loc='left', fontsize=10.5, fontweight='bold')
            if i == 0:
                ax.set_ylabel('AUC difference (graph $-$ no graph)')
        h = [Line2D([], [], marker='o', ls='', color=c, alpha=0.8, ms=7, label=lab) for lab, c in GNN.values()]
        h += [Line2D([], [], marker='*', ls='', mfc='white', mec=INK, ms=13, label='Selected graph model'),
              Line2D([], [], marker='s', ls='', mfc=GREEN, mec=INK, ms=8, label='Selected no-graph model'),
              Patch(color=BAND, label='Equivalence margin ($\\pm$0.05)')]
        fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.53, 0.0), fontsize=9, handletextpad=0.3, columnspacing=1.1)
        save(fig, 'fig7_graph_configurations', tight=False)


# ── Figure 8 ────────────────────────────────────────────────────────────────────────────────────
def fig8_when_graph_helps():
    from scipy.stats import spearmanr
    V, M = C.mechanism()
    real = ['ct_features', 'clinical_variables', 'random']
    pub = ['parisot', 'hgnn']
    informed = sorted(g for g in M.graph.unique() if g.startswith('informed'))
    col = {'ct_features': BLUE, 'clinical_variables': PURPLE, 'random': GREY, 'parisot': RED, 'hgnn': ORANGE}
    with plt.rc_context({'axes.labelsize': 9.5, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5}):
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
        # a: why CT links add nothing: information in neighbours vs redundancy
        ax = axes[0, 0]
        for g in real:
            x = M[M.graph == g]
            ax.scatter(x.redundancy_r2, x.neighbour_label_auc, s=34, color=col[g], edgecolor='white', lw=0.5,
                       label=C.GRAPH_NAMES[g], zorder=3)
        ax.axhline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xlabel('Redundancy: neighbours\' features predicted\nfrom own features ($R^2$)')
        ax.set_ylabel('Outcome information in neighbours\n(neighbour-label AUC)')
        ax.legend(loc='lower right', fontsize=7.8)
        ax.set_title('CT-feature links are redundant')
        # b: real and published graphs vs their no-graph versions
        ax = axes[0, 1]
        names = real + pub
        for j, g in enumerate(names):
            d = V[V.variant == g].delta.values
            ax.boxplot(d, positions=[j], widths=0.55, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=col[g], alpha=0.45, edgecolor=col[g]), medianprops=dict(color=INK, lw=1.3),
                       whiskerprops=dict(color=col[g]), capprops=dict(color=col[g]))
            ax.scatter(np.full(len(d), j) + np.random.default_rng(j).uniform(-0.15, 0.15, len(d)), d, s=7, color=col[g], alpha=0.7, zorder=3)
        ax.axhspan(-0.05, 0.05, color=BAND, zorder=0); ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(['CT\nfeatures', 'Clinical\nvariables', 'Random', 'Population\nGCN', 'Hyper-\ngraph'])
        ax.set_ylabel('AUC difference\n(graph $-$ same network without graph)')
        ax.set_ylim(-0.12, 0.12)
        ax.set_title('Real-data and published graphs')
        # c: dose-response with informative links
        ax = axes[1, 0]
        qs = [0.0] + [float(g.split('q')[1]) for g in informed]
        gs = ['ct_features'] + informed
        for t, c in zip(C.TASKS, (BLUE, GREEN, ORANGE)):
            med = [V[(V.variant == g) & (V.task == t)].delta.median() for g in gs]
            ax.plot(np.array(qs) * 100, med, marker='o', color=c, lw=1.5, label=C.TNAME[t])
        ax.axhspan(-0.05, 0.05, color=BAND, zorder=0); ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel('Links replaced by patients with the same outcome (%)')
        ax.set_ylabel('AUC difference (graph $-$ no graph)\nmedian over settings')
        ax.legend(fontsize=7.8, loc='upper left')
        ax.set_title('Benefit appears only with informative links')
        # d: added information predicts the benefit
        ax = axes[1, 1]
        for g in informed + ['random', 'clinical_variables', 'ct_features']:
            x = M[M.graph == g]
            c = col.get(g, '#9ecae1' if g != 'ct_features' else BLUE)
            if g.startswith('informed'):
                c = plt.cm.Greens(0.35 + 0.6 * qs[gs.index(g)] / max(qs))
            ax.scatter(x.added_info, x.delta, s=24 if g in real else 20, color=c, edgecolor='white', lw=0.4, zorder=4 if g in real else 3)
        Md = M.dropna(subset=['added_info'])
        rho = spearmanr(Md.added_info, Md.delta).correlation
        ax.axhspan(-0.05, 0.05, color=BAND, zorder=0); ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8)
        ax.text(0.04, 0.95, f'Spearman $\\rho$ = {rho:.2f}', transform=ax.transAxes, va='top', fontsize=8.5, color=INK2)
        ax.set_xlabel('Information added by the neighbours\n(AUC gain over own features, logistic model)')
        ax.set_ylabel('AUC difference (graph $-$ no graph)')
        ax.set_title('Added information predicts the benefit')
        h = [Line2D([], [], marker='o', ls='', color=col[g], label=C.GRAPH_NAMES[g]) for g in ('ct_features', 'clinical_variables', 'random')]
        h += [Line2D([], [], marker='o', ls='', color=plt.cm.Greens(0.75), label='Informed links (simulation)')]
        ax.legend(handles=h, fontsize=7.3, loc='upper left', bbox_to_anchor=(0.0, 0.9))
        letters(axes, size=9.5)
        fig.tight_layout(h_pad=1.6, w_pad=1.6)
        save(fig, 'fig8_when_graph_helps')


# ── Supplementary figures ───────────────────────────────────────────────────────────────────────
def figS1_matched_pairs(D):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (c, ttl) in zip(axes, (('d_val', 'Validation'), ('d_test', 'External test'))):
        pos, ticks = 0, []
        for t in C.TASKS:
            for key, (lab, col) in GNN.items():
                vp = ax.violinplot(D[(D.task == t) & (D.model == key)][c].dropna().values, [pos], widths=0.8,
                                   showextrema=False, showmedians=True)
                for b in vp['bodies']:
                    b.set_facecolor(col); b.set_alpha(0.55); b.set_edgecolor('none')
                vp['cmedians'].set_color(INK)
                ticks.append(pos); pos += 1
            pos += 0.6
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(ticks)
        ax.set_xticklabels([GNN[k][0] for _ in C.TASKS for k in GNN], fontsize=6.3, rotation=90)
        for k, t in enumerate(C.TASKS):
            ax.text(k * 3.6 + 1, 1.02, C.TNAME[t], transform=ax.get_xaxis_transform(), ha='center', fontsize=7, weight='bold')
        ax.set_title(ttl, pad=12)
    axes[0].set_ylabel('$\\Delta$AUC, graph $-$ no graph')
    fig.tight_layout()
    save(fig, 'figS1_matched_pairs')


def figS2_seed_robustness():
    O = pd.read_csv(C.PG / f'{C.PREFIX}_seed_robustness.csv')
    O = O[O.inputs != 'clinical']
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, t in zip(axes, C.TASKS):
        pos, ticks, tl = 0, [], []
        for d in C.DESIGNS:
            for i in C.INPUTS:
                for fm, col in (('graph', BLUE), ('mlp', GREEN)):
                    x = O[(O.task == t) & (O.design == d) & (O.inputs == i) & (O.family == fm)]
                    ax.scatter(np.full(len(x), pos) + np.random.default_rng(0).uniform(-0.12, 0.12, len(x)), x.ours,
                               s=7, color=col, alpha=0.7, zorder=3)
                    ax.scatter(pos, x.reported.iloc[0], marker='_', s=120, color=INK, zorder=4)
                    pos += 1
                ax.plot([pos - 2.4, pos - 0.6], [C.CNN_AUC[(d, i)][t]] * 2, color=RED, lw=1.2)
                ticks.append(pos - 1.5)
                tl.append(f"{'CV' if d == 'MATEUS_CV' else 'Split'}\n{'radiomics' if i == 'imaging' else '+ clinical'}")
                pos += 0.7
        ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=6.3)
        ax.set_title(C.TNAME[t])
        ax.set_ylabel('External AUC' if t == 'LR' else '')
    h = [Line2D([], [], marker='o', ls='', color=BLUE, label='Graph model, re-run'),
         Line2D([], [], marker='o', ls='', color=GREEN, label='No-graph model, re-run'),
         Line2D([], [], marker='_', ls='', ms=10, color=INK, label='Reported (seeds 0-9)'),
         Line2D([], [], color=RED, label='Published CNN')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, 'figS2_seed_robustness')


def figS3_all_configurations():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), sharey=True)
    for ax, t in zip(axes, C.TASKS):
        for j, (d, i) in enumerate([(d, i) for d in C.DESIGNS for i in C.INPUTS]):
            S, col = C.grid_results(t, d)
            gs, ms = S[(S.inputs == i) & S.model.isin(C.GRAPH)], S[(S.inputs == i) & (S.model == 'mlp')]
            ax.boxplot(gs[col].values, positions=[j], widths=0.5, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor='#d6e4f2', edgecolor=BLUE, lw=0.8), medianprops=dict(color=BLUE, lw=1.4),
                       whiskerprops=dict(color=BLUE, lw=0.8), capprops=dict(color=BLUE, lw=0.8))
            ax.scatter(j + 0.33, ms[col].median(), marker='s', s=20, color=GREEN, zorder=4)
            ax.scatter(j, gs.loc[gs.val_auc.idxmax(), col], marker='o', s=34, facecolor='white', edgecolor=INK, lw=1.2, zorder=5)
            ax.plot([j - 0.3, j + 0.3], [C.CNN_AUC[(d, i)][t]] * 2, color=RED, lw=1.6, zorder=4)
        ax.axhline(0.5, color=GREY, ls='--', lw=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(['CV\nradiomics', 'CV\n+ clinical', 'Split\nradiomics', 'Split\n+ clinical'], fontsize=6.6)
        ax.set_title(C.TNAME[t], fontsize=8.5)
        ax.set_ylim(0.3, 1.0)
    axes[0].set_ylabel('External AUC')
    h = [Patch(facecolor='#d6e4f2', edgecolor=BLUE, label='162 graph configurations'),
         Line2D([], [], marker='o', ls='', mfc='white', mec=INK, label='Configuration selected on validation'),
         Line2D([], [], marker='s', ls='', color=GREEN, label='No-graph models (median)'),
         Line2D([], [], color=RED, lw=1.6, label='Published CNN')]
    fig.legend(handles=h, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.07), fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
    save(fig, 'figS3_all_configurations')


if __name__ == '__main__':
    if '--no-ct' not in sys.argv:
        fig1_region_of_interest()
    fig3_graph_vs_no_graph()
    _, curves = C.risk_groups()
    fig4_risk_groups(curves)
    fig5_calibration(curves)
    fig6_model_comparison(C.family_selection(), C.conventional_selected())
    D = C.matched_pairs()
    fig7_graph_configurations(D)
    fig8_when_graph_helps()
    figS1_matched_pairs(D)
    figS2_seed_robustness()
    figS3_all_configurations()
