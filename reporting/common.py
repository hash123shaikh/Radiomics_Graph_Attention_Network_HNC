"""Shared paths, names and result loaders for make_figures.py and make_tables.py.

Everything is read from the files written by the pipeline in outputs/results/ (no retraining):
  population_graph/popgnn_burden_total_*   train_population_graph.py, compare_graph_mlp.py, seed_robustness.py
  conventional/classical_total_*           train_conventional_classifiers.py
  evaluation/*.csv                         evaluate.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hnc_popgraph import config  # noqa: E402
from hnc_popgraph.benchmark import CNN_AUC  # noqa: E402,F401

PG = config.GRAPH_RESULTS                    # outputs/results/population_graph
CL = config.CLASSICAL_RESULTS                # outputs/results/conventional
EV = PG.parent / 'evaluation'                # outputs/results/evaluation
MX = PG.parent / 'mechanism'                 # outputs/results/mechanism (graph_mechanisms.py)
FIGURES = ROOT / 'figures'
TABLES = ROOT / 'tables'
PREFIX = 'popgnn_burden_total'               # whole-tumour features + tumour-burden clinical variables

TASKS = ['LR', 'DM', 'OS']
DESIGNS = ['MATEUS_CV', 'MATEUS_COHORT']     # 5-fold cross-validation; split by centre
INPUTS = ['imaging', 'imaging+clinical']
GRAPH = ('gcn', 'sage', 'gat')
TNAME = {'LR': 'Locoregional recurrence', 'DM': 'Distant metastasis', 'OS': 'Death'}
TFULL = {'LR': 'Locoregional recurrence within 2 years', 'DM': 'Distant metastasis within 2 years',
         'OS': 'Death within 4 years'}
DNAME = {'MATEUS_CV': '5-fold CV', 'MATEUS_COHORT': 'Cohort split'}
INAME = {'imaging': 'radiomics', 'imaging+clinical': 'radiomics + clinical', 'clinical': 'clinical only'}
MODEL = {'gcn': 'GCN', 'sage': 'GraphSAGE', 'gat': 'GAT', 'mlp': 'MLP'}


def grid_results(task, design):
    """One row per configuration (validation and external AUC), with the column holding the external AUC."""
    S = pd.read_csv(PG / f'{PREFIX}_{task}_{design}.csv')
    return S, ('test_auc_fold_mean' if design == 'MATEUS_CV' else 'test_auc')


def family_selection():
    """Graph and no-graph models selected on validation for every task, design and input set."""
    return pd.read_csv(PG / f'{PREFIX}_family_selection.csv')


def conventional_selected():
    """Conventional classifier selected on validation, with per-fold range (CV) or bootstrap CI (cohort split)."""
    from sklearn.metrics import roc_auc_score
    from hnc_popgraph.stats import bootstrap_auc_ci
    rows = []
    for t in TASKS:
        for d in DESIGNS:
            S = pd.read_csv(CL / f'classical_total_{t}_{d}.csv')
            P = pd.read_csv(CL / f'classical_total_pred_{t}_{d}.csv.gz')
            for i in INPUTS + ['clinical']:
                b = S[S.inputs == i].sort_values('val_auc', ascending=False).iloc[0]
                te = P[(P.config == b.config) & (P.split == 'test')]
                fa = [roc_auc_score(x.label, x.prob) for _, x in te.groupby('fold')]
                pooled = te.groupby('patient_id').agg(label=('label', 'first'), prob=('prob', 'mean'))
                lo, hi = bootstrap_auc_ci(pooled.label.values, pooled.prob.values)
                rows.append(dict(task=t, design=d, inputs=i, config=b.config,
                                 ours=b.test_auc_fold_mean if d == 'MATEUS_CV' else b.test_auc,
                                 fold_min=min(fa), fold_max=max(fa), ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def simple_baselines():
    """Logistic regression on tumour volume, on the clinical variables, and on both (evaluate.py)."""
    return pd.read_csv(EV / 'simple_baselines.csv')


def _selected_config(task, family):
    S, _ = grid_results(task, 'MATEUS_COHORT')
    S = S[S.inputs == 'imaging+clinical']
    S = S[S.model.isin(GRAPH)] if family == 'graph' else S[S.model == 'mlp']
    return S.loc[S.val_auc.idxmax(), 'config']


def _predictions(task, cfg):
    P = pd.read_csv(PG / f'{PREFIX}_pred_{task}_MATEUS_COHORT.csv.gz')
    P = P[P.config == cfg]
    return P[P.split == 'val'], P[P.split == 'test'].set_index('patient_id')


def risk_groups():
    """Low / intermediate / high predicted risk on the external test cohort (cohort split, radiomics + clinical).

    Cut-offs are the tertiles of the predicted risk of the validation patients, so no test outcome is used.
    Returns (summary table, {task: (graph test predictions, no-graph test predictions)}).
    """
    rows, curves = [], {}
    for t in TASKS:
        out = {}
        for fam in ('graph', 'mlp'):
            v, te = _predictions(t, _selected_config(t, fam))
            cut = np.quantile(v.prob, [1 / 3, 2 / 3])
            out[fam] = te.assign(group=np.digitize(te.prob, cut))
        g, m = out['graph'], out['mlp'].loc[out['graph'].index]
        curves[t] = (g, m)
        agree, rho = (g.group == m.group).mean(), spearmanr(g.prob, m.prob).correlation
        for fam, te in (('graph', g), ('mlp', m)):
            r = dict(task=t, model=fam, agreement=agree, spearman=rho)
            for k, nm in enumerate(('low', 'intermediate', 'high')):
                s = te[te.group == k]
                r[f'{nm}_n'], r[f'{nm}_events'] = len(s), int(s.label.sum())
            r['all_n'], r['all_events'] = len(te), int(te.label.sum())
            rows.append(r)
    return pd.DataFrame(rows), curves


def matched_pairs():
    """Every graph configuration minus the no-graph model with identical features (external AUC), 1944 pairs."""
    rows = []
    for t in TASKS:
        for d in DESIGNS:
            S, col = grid_results(t, d)
            S = S[S.inputs.isin(INPUTS)]
            m = S[S.model == 'mlp'].set_index(['featset', 'fs', 'k', 'inputs'])
            g = S[S.model.isin(GRAPH)].copy()
            key = list(zip(g.featset, g.fs, g.k, g.inputs))
            g['d_test'] = g[col].values - m.loc[key, col].values
            g['d_val'] = g.val_auc.values - m.loc[key, 'val_auc'].values
            g['task'], g['design'] = t, d
            rows.append(g)
    D = pd.concat(rows)
    assert len(D) == 1944, len(D)
    return D


GRAPH_NAMES = {'ct_features': 'CT features (main analysis)', 'clinical_variables': 'Clinical variables',
               'random': 'Random links', 'parisot': 'Population GCN (Parisot et al.)', 'hgnn': 'Hypergraph network (HGNN)'}


def mechanism():
    """Graph statistics and graph-minus-control AUC per setting, for every graph variant (graph_mechanisms.py).

    added_info = AUC gain when the neighbours' mean outcome is added to a logistic model of the patient's own
    features (test patients); excess_homophily = share of neighbours with the same outcome minus chance.
    """
    V = pd.read_csv(MX / 'graph_variants.csv')
    S = pd.read_csv(MX / 'graph_statistics.csv')
    S['added_info'] = S.lr_own_plus_neighbours_auc - S.lr_own_auc
    S['excess_homophily'] = S.homophily - S.homophily_random
    keys = ['task', 'design', 'inputs']
    s = S.groupby(keys + ['graph'])[['added_info', 'excess_homophily', 'neighbour_label_auc', 'redundancy_r2']].mean().reset_index()
    v = V.groupby(keys + ['variant']).agg(delta=('delta', 'mean'), equivalent=('equivalent', 'mean'),
                                           better=('better', 'mean')).reset_index().rename(columns={'variant': 'graph'})
    return V, s.merge(v, on=keys + ['graph'], how='right')
