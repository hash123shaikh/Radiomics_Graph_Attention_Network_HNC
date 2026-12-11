"""
Analyses added in revision (requested by the internal review of the rejected submission), computed from the
predictions already saved by the training scripts (no retraining).

  A. equivalence  selected graph vs selected MLP on HN1: paired bootstrap, 90% CI, margin +-0.05 AUC (TOST)
  B. matched      every graph configuration vs the MLP with identical features: median external AUC difference
                  per endpoint with a patient-level (cluster) bootstrap 95% CI, so that the correlation between
                  configurations evaluated on the same patients is respected
  C. grid         distribution of the external AUC over all graph configurations of each setting (median, IQR,
                  share above the CNN) and Spearman correlation between validation and external AUC
  D. region       selected whole-tumour GNN minus selected primary-GTV GNN on HN1 (paired bootstrap, cohort split),
                  for all features and restricted to the 107 original + shape features shared by both regions
  E. baselines    logistic regression on GTV volume alone and on the clinical variables (whole tumour and primary)
  F. calibration  calibration intercept and slope of the selected whole-tumour GNN (cohort split)

  python scripts/revision_checks.py -> outputs/results/revision/*.csv
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

import _paths  # noqa: F401
from hnc_popgraph import config
from hnc_popgraph.benchmark import CNN_AUC

G = config.GRAPH_RESULTS
C = G.parent / 'conventional'
OUT = G.parent / 'revision'; OUT.mkdir(parents=True, exist_ok=True)
TASKS, DESIGNS, INPUTS = ['LR', 'DM', 'OS'], ['MATEUS_CV', 'MATEUS_COHORT'], ['imaging', 'imaging+clinical']
GRAPH = ('gcn', 'sage', 'gat')
NB, MARGIN = 2000, 0.05
rng = np.random.default_rng(2026)


def auc_rows(y, P):
    """AUC of every row of P (configs x patients) against labels y (Mann-Whitney, ties averaged)."""
    r = rankdata(P, axis=1); n1 = y.sum(); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def test_matrix(prefix, task, design):
    """HN1 probabilities of every configuration (CV: averaged over the five fold models)."""
    P = pd.read_csv(G / f'{prefix}_pred_{task}_{design}.csv.gz')
    te = P[P.split == 'test'].groupby(['config', 'patient_id']).agg(label=('label', 'first'), prob=('prob', 'mean')).reset_index()
    M = te.pivot(index='config', columns='patient_id', values='prob')
    y = te.drop_duplicates('patient_id').set_index('patient_id').label.loc[M.columns].values.astype(int)
    return M, y


def boot_idx(y):
    out = []
    while len(out) < NB:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): out.append(i)
    return out


def res(prefix, task, design):
    return pd.read_csv(G / f'{prefix}_{task}_{design}.csv')


eq, mt, grid, reg, cal = [], [], [], [], []
PFX = 'popgnn_burden_total'
for task in TASKS:
    deltas_by_boot = []          # for B: per bootstrap, list of matched deltas pooled over settings of this task
    pooled_obs = []
    for design in DESIGNS:
        M, y = test_matrix(PFX, task, design); BI = boot_idx(y)
        R = res(PFX, task, design)
        for inputs in INPUTS + ['clinical']:
            S = R[R.inputs == inputs]
            g = S[S.model.isin(GRAPH)].loc[lambda d: d.val_auc.idxmax()]; m = S[S.model == 'mlp'].loc[lambda d: d.val_auc.idxmax()]
            # A. equivalence of the two selected models
            pg, pm = M.loc[g.config].values, M.loc[m.config].values
            obs = auc_rows(y, pg[None])[0] - auc_rows(y, pm[None])[0]
            d = np.array([auc_rows(y[i], np.vstack([pg[i], pm[i]])) @ [1, -1] for i in BI])
            lo90, hi90 = np.percentile(d, [5, 95]); lo95, hi95 = np.percentile(d, [2.5, 97.5])
            eq.append(dict(task=task, design=design, inputs=inputs, graph_config=g.config, mlp_config=m.config, delta=obs,
                           ci95_lo=lo95, ci95_hi=hi95, ci90_lo=lo90, ci90_hi=hi90, equivalent=(lo90 > -MARGIN) and (hi90 < MARGIN)))
            if inputs == 'clinical': continue
            # B. matched configurations (same feature set, selector, k, inputs)
            gs = S[S.model.isin(GRAPH)].copy(); ms = S[S.model == 'mlp'].set_index(['featset', 'fs', 'k'])
            gs['mlp_cfg'] = [ms.loc[(a, b, c)].config if (a, b, c) in ms.index else None for a, b, c in zip(gs.featset, gs.fs, gs.k)]
            gs = gs[gs.mlp_cfg.notna()]
            A = M.loc[gs.config].values; Bm = M.loc[gs.mlp_cfg].values
            pooled_obs.append(auc_rows(y, A) - auc_rows(y, Bm))
            deltas_by_boot.append(np.array([auc_rows(y[i], A[:, i]) - auc_rows(y[i], Bm[:, i]) for i in BI[:500]]))
            # C. distribution over the graph grid
            cnn = CNN_AUC[(design, inputs)][task]
            ext = S[S.model.isin(GRAPH)].test_auc_fold_mean if design == 'MATEUS_CV' else S[S.model.isin(GRAPH)].test_auc
            rho = spearmanr(S[S.model.isin(GRAPH)].val_auc, ext).correlation
            grid.append(dict(task=task, design=design, inputs=inputs, n_configs=len(ext), selected=(g.test_auc_fold_mean if design == 'MATEUS_CV' else g.test_auc),
                             median=ext.median(), q1=ext.quantile(.25), q3=ext.quantile(.75), cnn=cnn, frac_above_cnn=(ext > cnn).mean(),
                             frac_above_cnn_by_005=(ext > cnn + .05).mean(), frac_below_cnn_by_005=(ext < cnn - .05).mean(), spearman_val_ext=rho))
    obs_all = np.concatenate(pooled_obs); boot_med = []
    for b in range(500):
        boot_med.append(np.median(np.concatenate([D[b] for D in deltas_by_boot])))
    mt.append(dict(task=task, n_pairs=len(obs_all), median_delta=np.median(obs_all), ci95_lo=np.percentile(boot_med, 2.5),
                   ci95_hi=np.percentile(boot_med, 97.5), frac_graph_better=(obs_all > 0).mean()))

# D. region: whole tumour vs primary GTV, both with tumour-burden clinical variables, cohort split (single models)
for task in TASKS:
    Mw, y = test_matrix('popgnn_burden_total', task, 'MATEUS_COHORT'); Mp, yp = test_matrix('popgnn_burden', task, 'MATEUS_COHORT')
    Mp = Mp[Mw.columns]; BI = boot_idx(y)
    Rw, Rp = res('popgnn_burden_total', task, 'MATEUS_COHORT'), res('popgnn_burden', task, 'MATEUS_COHORT')
    for inputs in INPUTS:
        for fset, keep in [('all features', lambda d: d.featset != 'clinical'), ('original + shape only', lambda d: d.featset == 'orig+shape')]:
            sw = Rw[(Rw.inputs == inputs) & Rw.model.isin(GRAPH) & keep(Rw)].loc[lambda d: d.val_auc.idxmax()]
            sp = Rp[(Rp.inputs == inputs) & Rp.model.isin(GRAPH) & keep(Rp)].loc[lambda d: d.val_auc.idxmax()]
            pw, pp = Mw.loc[sw.config].values, Mp.loc[sp.config].values
            aw, ap = auc_rows(y, pw[None])[0], auc_rows(y, pp[None])[0]
            d = np.array([auc_rows(y[i], np.vstack([pw[i], pp[i]])) @ [1, -1] for i in BI])
            reg.append(dict(task=task, inputs=inputs, features=fset, whole=aw, primary=ap, delta=aw - ap,
                            ci95_lo=np.percentile(d, 2.5), ci95_hi=np.percentile(d, 97.5)))
    # F. calibration of the selected whole-tumour GNN (imaging + clinical)
    sw = Rw[(Rw.inputs == 'imaging+clinical') & Rw.model.isin(GRAPH)].loc[lambda d: d.val_auc.idxmax()]
    p = np.clip(Mw.loc[sw.config].values, 1e-4, 1 - 1e-4); lp = np.log(p / (1 - p))
    slope = LogisticRegression(C=1e6).fit(lp[:, None], y).coef_[0, 0]
    import statsmodels.api as sm
    icpt = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    cal.append(dict(task=task, config=sw.config, mean_predicted=p.mean(), observed=y.mean(), cal_intercept=icpt, cal_slope=slope))

# E. simple baselines (logistic regression, C = 0.3) already computed by train_conventional_classifiers.py
base = []
for region, pre in [('whole tumour', 'classical_total'), ('primary GTV', 'classical')]:
    for task in TASKS:
        for design in DESIGNS:
            df = pd.read_csv(C / f'{pre}_{task}_{design}.csv')
            for fs, inp, name in [('volume', 'imaging', 'GTV volume'), ('clinical', 'clinical', 'clinical (extended)'), ('volume', 'imaging+clinical', 'GTV volume + clinical (extended)')]:
                r = df[(df.featset == fs) & (df.inputs == inp)]
                if len(r): r = r.iloc[0]; base.append(dict(region=region, task=task, design=design, model=name,
                                                            external_auc=r.test_auc_fold_mean if design == 'MATEUS_CV' else r.test_auc))

for name, rows in [('equivalence', eq), ('matched_cluster', mt), ('grid_distribution', grid), ('region_paired', reg),
                   ('calibration', cal), ('simple_baselines', base)]:
    pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False)
    print(f'\n== {name}'); print(pd.DataFrame(rows).drop(columns=[c for c in ['graph_config', 'mlp_config', 'config'] if c in pd.DataFrame(rows)]).round(3).to_string(index=False))
