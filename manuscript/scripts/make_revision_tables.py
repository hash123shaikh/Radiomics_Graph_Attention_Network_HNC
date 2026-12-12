"""
Tables and numbers added in the revision, generated from outputs/results/revision/*.csv
(scripts/revision_checks.py) and the saved selection results.
    python manuscript/scripts/make_revision_tables.py
Writes manuscript/tables/numbers_revision.tex, table_paired.tex (with 90% CI and equivalence),
       table_ablation.tex (no win counts; matched-feature rows), tabS_grid.tex
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent; MS = HERE.parent; PROJ = MS.parent
sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(PROJ / 'scripts'))
from hnc_popgraph import config  # noqa: E402
from hnc_popgraph.benchmark import CNN_AUC  # noqa: E402

PG = config.GRAPH_RESULTS; RV = PG.parent / 'revision'; TAB = MS / 'tables'
TASKS = ['LR', 'DM', 'OS']; DESIGNS = ['MATEUS_CV', 'MATEUS_COHORT']; INPUTS = ['imaging', 'imaging+clinical']
DN = {'MATEUS_CV': '5-fold CV', 'MATEUS_COHORT': 'Cohort split'}
IN = {'imaging': 'Imaging', 'imaging+clinical': 'Imaging + clinical', 'clinical': 'Clinical'}
TL = {'LR': 'Locoregional recurrence (2 years)', 'DM': 'Distant metastasis (2 years)', 'OS': 'Overall survival (4 years)'}
MODEL = {'gcn': 'GCN', 'sage': 'GraphSAGE', 'gat': 'GAT'}
GRAPH = ('gcn', 'sage', 'gat')
NUM = {}


def m(v, d=3):
    s = f'{v:+.{d}f}'
    return ('$-$' + s[1:]) if s.startswith('-') else s


def p(v, d=2):
    s = f'{v:.{d}f}'
    return ('$-$' + s[1:]) if s.startswith('-') else s


# ---------------------------------------------------------------- Table 5: graph vs MLP with equivalence
E = pd.read_csv(RV / 'equivalence.csv')
P = pd.read_csv(PG / 'popgnn_burden_total_graph_vs_mlp_paired.csv')
rows = []
for t in TASKS:
    rows.append(f'\\grouprow{{7}}{{{TL[t]}}}')
    for d in DESIGNS:
        first = True
        for i in INPUTS + ['clinical']:
            e = E[(E.task == t) & (E.design == d) & (E.inputs == i)].iloc[0]
            q = P[(P.task == t) & (P.design == d) & (P.inputs == i)].iloc[0]
            rows.append(f"{DN[d] if first else ''} & {IN[i]} & {q.graph_test:.2f} & {q.mlp_test:.2f} & {m(e.delta)} [{m(e.ci95_lo)}, {m(e.ci95_hi)}] & "
                        f"[{m(e.ci90_lo)}, {m(e.ci90_hi)}] & {'yes' if e.equivalent else 'no'} \\\\")
            first = False
body = r"""% Table 3. Graph versus the same network without the graph, with an equivalence test (revision).
\begin{table*}[!htb]
\centering
\begin{widetab}
\caption{Does the graph help? External AUC on HN1 of the graph model (GNN) and of the same network without the graph (MLP), each chosen on validation, with an equivalence test against a margin of $\pm$0.05}\label{tab:paired}
\tabsetup
\begin{tabularx}{\linewidth}{Q{1.65cm} Q{2.75cm} P{1.1cm} P{1.25cm} P{3.3cm} P{2.3cm} C}
\toprule
\tabh{Design} & \tabh{Inputs} & \tabh{Graph AUC} & \tabh{No-graph AUC} & \tabh{$\Delta$AUC [95\% CI]}$^{a}$ & \tabh{90\% CI}$^{a}$ & \tabh{Equivalent}$^{b}$ \\
\midrule
""" + '\n'.join(rows) + r"""
\botrule
\end{tabularx}
\tabnote{$\Delta$AUC, graph minus no graph. Graph, best of GCN, GraphSAGE and GAT on validation; no graph, the same network with the graph layers replaced by ordinary layers (MLP). AUCs are computed from the predictions averaged over the five fold models (CV) or from the single model (cohort split), which is why the CV values differ slightly from the mean of per-fold AUCs in Table~\ref{tab:main}. $^{a}$Paired patient-level bootstrap (2000 resamples). $^{b}$Equivalent when the 90\% CI lies within $\pm$0.05 (two one-sided tests at the 5\% level).}
\end{widetab}
\end{table*}
"""
(TAB / 'table_paired.tex').write_text(body)
im = E[E.inputs != 'clinical']
NUM['eqN'] = str(int(E.equivalent.sum())); NUM['eqTotal'] = str(len(E))
NUM['eqImgN'] = str(int(im.equivalent.sum())); NUM['eqImgTotal'] = str(len(im))
NUM['eqDeltaMin'] = m(E.delta.min()); NUM['eqDeltaMax'] = m(E.delta.max())

# ---------------------------------------------------------------- matched pairs with cluster bootstrap
Mt = pd.read_csv(RV / 'matched_cluster.csv')
for _, r in Mt.iterrows():
    NUM[f'mc{r.task}Med'] = m(r.median_delta); NUM[f'mc{r.task}Lo'] = m(r.ci95_lo); NUM[f'mc{r.task}Hi'] = m(r.ci95_hi)
    NUM[f'mc{r.task}Frac'] = f'{100 * r.frac_graph_better:.0f}'
NUM['mcN'] = str(int(Mt.n_pairs.sum()))
NUM['mcFracAll'] = f'{100 * (Mt.frac_graph_better * Mt.n_pairs).sum() / Mt.n_pairs.sum():.0f}'

# ---------------------------------------------------------------- Table 4: ablation without win counts, with matched features
REPS = [('popgnn', 'Primary GTV', 'T, N, volume'), ('popgnn_burden', 'Primary GTV', 'T, N, burden'),
        ('popgnn_total', 'Primary + nodal GTV', 'T, N, volume'), ('popgnn_burden_total', 'Primary + nodal GTV', 'T, N, burden')]


def best(prefix, t, d, i, only_os=False):
    R = pd.read_csv(PG / f'{prefix}_{t}_{d}.csv')
    R = R[(R.inputs == i) & R.model.isin(GRAPH) & (R.featset != 'clinical')]
    if only_os: R = R[R.featset == 'orig+shape']
    b = R.loc[R.val_auc.idxmax()]
    return b.test_auc_fold_mean if d == 'MATEUS_CV' else b.test_auc


cnn = [CNN_AUC[(d, i)][t] for t in TASKS for d in DESIGNS for i in INPUTS]
lines = ['\\rowcolor{tabgroup}CNN$^{a}$ & -- & ' + ' & '.join(f'{v:.2f}' for v in cnn) + ' \\\\',
         '\\multicolumn{14}{@{}l}{\\textit{All features of each region (primary GTV: 1223; primary + nodal GTV: 479)}} \\\\']
for pre, reg, cl in REPS:
    lines.append(f'{reg} & {cl} & ' + ' & '.join(f'{best(pre, t, d, i):.2f}' for t in TASKS for d in DESIGNS for i in INPUTS) + ' \\\\')
lines.append('\\multicolumn{14}{@{}l}{\\textit{Same 107 original and shape features in both regions}$^{b}$} \\\\')
for pre, reg, cl in REPS:
    lines.append(f'{reg} & {cl} & ' + ' & '.join(f'{best(pre, t, d, i, True):.2f}' for t in TASKS for d in DESIGNS for i in INPUTS) + ' \\\\')
body = r"""% Table 4. Representation ablation (2 x 2): tumour region x clinical variables (revision: no win counts, matched features).
\begin{table*}[!htb]
\centering
\caption{Representation ablation: external AUC on HN1 of the GNN chosen on validation for each combination of radiomic tumour region and clinical variables, with all features of each region and with the same original and shape features in both regions}\label{tab:ablation}
\tabsetup\setlength{\tabcolsep}{2.6pt}
\begin{tabularx}{\textwidth}{Q{3.3cm} Q{1.9cm} *{12}{C}}
\toprule
 & & \multicolumn{4}{c}{\tabh{LR (2 years)}} & \multicolumn{4}{c}{\tabh{DM (2 years)}} & \multicolumn{4}{c}{\tabh{OS (4 years)}} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-14}
 & & \multicolumn{2}{c}{\tabh{CV}} & \multicolumn{2}{c}{\tabh{Cohort}} & \multicolumn{2}{c}{\tabh{CV}} & \multicolumn{2}{c}{\tabh{Cohort}} & \multicolumn{2}{c}{\tabh{CV}} & \multicolumn{2}{c}{\tabh{Cohort}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}
\tabh{Tumour region} & \tabh{Clinical} & \tabh{Img} & \tabh{+Cl} & \tabh{Img} & \tabh{+Cl} & \tabh{Img} & \tabh{+Cl} & \tabh{Img} & \tabh{+Cl} & \tabh{Img} & \tabh{+Cl} & \tabh{Img} & \tabh{+Cl} \\
\midrule
""" + '\n'.join(lines) + r"""
\botrule
\end{tabularx}
\tabnote{CV: mean of the per-fold AUCs; Cohort: AUC in the cohort split. Img, imaging; +Cl, imaging and clinical; volume, GTV volume in four bins; burden, volume bins of the total GTV with the logarithm of the nodal GTV volume and the number of nodal GTV structures. $^{a}$Published CNN, values from the original report. $^{b}$Configurations restricted to the 14 shape and 93 original-image features, whose values do not depend on the crop margin, so that the two regions differ only in the mask.}
\end{table*}
"""
(TAB / 'table_ablation.tex').write_text(body)

# ---------------------------------------------------------------- region paired, baselines, calibration, grid
Rg = pd.read_csv(RV / 'region_paired.csv')
for _, r in Rg.iterrows():
    k = f"rg{r.task}{'Img' if r.inputs == 'imaging' else 'Clin'}{'All' if r.features == 'all features' else 'OS'}"
    NUM[k] = f'{m(r.delta, 2)} ({m(r.ci95_lo, 2)} to {m(r.ci95_hi, 2)})'
B = pd.read_csv(RV / 'simple_baselines.csv')
for _, r in B.iterrows():
    k = f"bl{'W' if r.region == 'whole tumour' else 'P'}{r.task}{'CV' if r.design == 'MATEUS_CV' else 'Coh'}" + \
        {'GTV volume': 'Vol', 'clinical (extended)': 'Clin', 'GTV volume + clinical (extended)': 'VolClin'}[r.model]
    NUM[k] = f'{r.external_auc:.2f}'
Ca = pd.read_csv(RV / 'calibration.csv')
for _, r in Ca.iterrows():
    NUM[f'cal{r.task}Slope'] = p(r.cal_slope); NUM[f'cal{r.task}Int'] = p(r.cal_intercept)
    NUM[f'cal{r.task}Pred'] = f'{r.mean_predicted:.2f}'; NUM[f'cal{r.task}Obs'] = f'{r.observed:.2f}'
Gd = pd.read_csv(RV / 'grid_distribution.csv')
rows = []
for t in TASKS:
    rows.append(f'\\grouprow{{8}}{{{TL[t]}}}')
    for d in DESIGNS:
        first = True
        for i in INPUTS:
            g = Gd[(Gd.task == t) & (Gd.design == d) & (Gd.inputs == i)].iloc[0]
            rows.append(f"{DN[d] if first else ''} & {IN[i]} & {g.cnn:.2f} & {g.selected:.2f} & {g['median']:.2f} ({g.q1:.2f}--{g.q3:.2f}) & "
                        f"{100 * g.frac_above_cnn:.0f} & {100 * g.frac_above_cnn_by_005:.0f} / {100 * g.frac_below_cnn_by_005:.0f} & {p(g.spearman_val_ext)} \\\\")
            first = False
body = r"""% Table S8. Distribution of the external AUC over the whole graph grid (revision).
\begin{table*}[!htb]
\centering
\caption{External AUC on HN1 over all 162 graph configurations of each setting (whole-tumour features, tumour-burden clinical variables), compared with the configuration chosen on validation and with the CNN}\label{tab:grid}
\tabsetup
\begin{tabularx}{\textwidth}{Q{2.0cm} Q{2.6cm} P{1.0cm} P{1.3cm} C P{1.5cm} P{2.0cm} P{1.4cm}}
\toprule
\tabh{Design} & \tabh{Inputs} & \tabh{CNN} & \tabh{Chosen} & \tabh{Median (IQR) of grid} & \tabh{\% above CNN} & \tabh{\% $>$0.05 above / below} & \tabh{$\rho$}$^{a}$ \\
\midrule
""" + '\n'.join(rows) + r"""
\botrule
\end{tabularx}
\tabnote{CV values are means of the per-fold AUCs. $^{a}$Spearman correlation between validation and external AUC across the 162 configurations.}
\end{table*}
"""
(TAB / 'tabS_grid.tex').write_text(body)
im = Gd
NUM['gridAbove'] = str(int((Gd['median'] > Gd.cnn + 0.05).sum())); NUM['gridBelow'] = str(int((Gd['median'] < Gd.cnn - 0.05).sum()))
NUM['gridWithin'] = str(int(((Gd['median'] - Gd.cnn).abs() <= 0.05).sum()))
NUM['gridRhoMin'] = p(Gd.spearman_val_ext.min()); NUM['gridRhoMax'] = p(Gd.spearman_val_ext.max())
(TAB / 'numbers_revision.tex').write_text('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(NUM.items())) + '\n')
print(len(NUM), 'numbers'); print({k: v for k, v in NUM.items() if k.startswith(('grid', 'eq', 'mcF'))})
sys.path.insert(0, str(Path(__file__).resolve().parent)); import table_colours; table_colours.main(sorted(TAB.glob('*.tex')))
