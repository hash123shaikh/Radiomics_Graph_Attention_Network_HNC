"""
Step 10. Why the patient graph does not help, and when it could.

For every endpoint, design and input set the node features of the selected graph model are kept fixed,
and only the graph is changed, so every comparison isolates the graph:

  1. mechanism   for each graph: edge homophily (share of training neighbours with the same outcome),
                 neighbour-label AUC (outcome information in the neighbours alone), feature redundancy
                 (R^2 of the neighbours' mean features predicted from the patient's own features), and the
                 gain in AUC when the neighbours' mean outcome is added to a logistic model of own features
  2a. edges      CT-feature kNN graph (as in the main analysis), clinical-variable kNN graph (information not
                 in the node features), random graph (control); GCN, GraphSAGE and GAT vs the same MLP
  2b. informed   the CT-feature graph with a fraction q of each patient's links replaced by training patients
                 with the same outcome (simulation of more informative links; it uses the outcome to build
                 the links and is therefore not a usable model, only a dose-response experiment)
  3. published   population-graph GCN (Chebyshev, phenotype-weighted edges; Parisot et al. 2018) and a
                 hypergraph network (HGNN), each against the same network without the graph

    python scripts/graph_mechanisms.py --n_jobs 18          train and save predictions + graph statistics
    python scripts/graph_mechanisms.py --summarise          external AUC, paired bootstrap, tables
-> outputs/results/mechanism/
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import ChebConv, HypergraphConv

import _paths  # noqa: F401
import train_population_graph as R
from hnc_popgraph.features import clinical_matrix

warnings.filterwarnings('ignore')
OUT = R.OUT.parent / 'mechanism'
OUT.mkdir(parents=True, exist_ok=True)
TASKS, DESIGNS, INPUTS = ['LR', 'DM', 'OS'], ['MATEUS_CV', 'MATEUS_COHORT'], ['imaging', 'imaging+clinical']
GNN = ('gcn', 'sage', 'gat')
Q_LEVELS = (0.02, 0.05, 0.1, 0.2, 0.3)


# ── graphs ──────────────────────────────────────────────────────────────────────────────────────
def random_edges(n, train_idx, k, rng):
    tr = np.asarray(train_idx)
    src, dst = [], []
    for i in range(n):
        pool = tr[tr != i]
        src += list(rng.choice(pool, k, replace=False)); dst += [i] * k
    return torch.tensor([src, dst], dtype=torch.long)


def informed_edges(ei, y, train_idx, q, rng):
    """Replace each link of ei, with probability q, by a random training patient with the node's outcome."""
    tr = np.asarray(train_idx)
    by = {c: tr[y[tr] == c] for c in (0, 1)}
    src, dst = ei.numpy().copy()
    for e in np.nonzero(rng.random(len(src)) < q)[0]:
        pool = by[int(y[dst[e]])]
        src[e] = rng.choice(pool[pool != dst[e]])
    return torch.tensor(np.vstack([src, dst]), dtype=torch.long)


def phenotype_graph(X, P, n):
    """Parisot et al. 2018: w_ij = exp(-d_ij^2 / 2 sigma^2) x (number of matching phenotypes); all pairs."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8)
    d = 1 - np.corrcoef(Z) if Z.shape[1] > 1 else np.abs(Z - Z.T)
    sim = np.exp(-d ** 2 / (2 * np.mean(d) ** 2))
    pheno = sum((P[:, [j]] == P[:, [j]].T).astype(float) for j in range(P.shape[1]))
    W = sim * pheno
    np.fill_diagonal(W, 0)
    i, j = np.nonzero(W > 0)
    return torch.tensor(np.vstack([i, j]), dtype=torch.long), torch.tensor(W[i, j], dtype=torch.float32)


def hyperedges(ei, n):
    """HGNN: one hyperedge per node = the node and its k nearest training neighbours."""
    src, dst = ei.numpy()
    nodes = np.concatenate([np.arange(n), src])
    edges = np.concatenate([np.arange(n), dst])
    return torch.tensor(np.vstack([nodes, edges]), dtype=torch.long)


# ── published architectures and their no-graph versions ─────────────────────────────────────────
class Cheb(nn.Module):
    """Population GCN of Parisot et al.: Chebyshev convolutions (K=3); K=1 is the same network without graph."""
    def __init__(self, d_in, K, hidden=16, dropout=0.3):
        super().__init__()
        self.c1, self.c2 = ChebConv(d_in, hidden, K), ChebConv(hidden, 1, K)
        self.dropout = dropout

    def forward(self, x, ei, w):
        h = F.dropout(F.relu(self.c1(x, ei, w)), self.dropout, self.training)
        return self.c2(h, ei, w).squeeze(-1)


class HGNN(nn.Module):
    """Hypergraph network with the same layer structure as the main graph models (no-graph version = MLP)."""
    def __init__(self, d_in, hidden=32, dropout=0.5):
        super().__init__()
        self.c1, self.c2 = HypergraphConv(d_in, hidden), HypergraphConv(hidden, hidden)
        self.skip, self.out, self.dropout = nn.Linear(d_in, hidden), nn.Linear(hidden, 1), dropout

    def forward(self, x, he, _=None):
        x = F.dropout(x, 0.2, self.training)
        h = F.elu(self.c1(x, he) + self.skip(x))
        h = F.dropout(h, self.dropout, self.training)
        h = F.elu(self.c2(h, he)) + h
        return self.out(F.dropout(h, self.dropout, self.training)).squeeze(-1)


def fit_custom(make, X, y, train_idx, args, seed):
    """Same training as the main models (Adam 5e-3, weight decay 5e-3, 150 epochs, class-weighted loss)."""
    torch.manual_seed(seed); np.random.seed(seed)
    x, yt, tr = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(train_idx)
    pw = torch.tensor((1 - y[train_idx]).sum() / max(y[train_idx].sum(), 1), dtype=torch.float32)
    m = make()
    opt = torch.optim.Adam(m.parameters(), lr=5e-3, weight_decay=5e-3)
    for _ in range(R.EPOCHS):
        m.train(); opt.zero_grad()
        F.binary_cross_entropy_with_logits(m(x, *args)[tr], yt[tr], pos_weight=pw).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(x, *args)).numpy()


# ── graph statistics ────────────────────────────────────────────────────────────────────────────
def graph_stats(ei, X, y, n_tr, n_va, rng_seed=0):
    src, dst = ei.numpy()
    n = len(y)
    s, c = np.zeros(n), np.zeros(n)
    np.add.at(s, dst, y[src]); np.add.at(c, dst, 1)
    nl = s / np.maximum(c, 1)                                    # mean outcome of the training neighbours
    tr = dst < n_tr
    p = y[:n_tr].mean()
    te = np.arange(n_tr + n_va, n)
    nb = np.zeros_like(X); np.add.at(nb, dst, X[src]); nb /= np.maximum(c, 1)[:, None]
    lin = LinearRegression().fit(X[:n_tr], nb[:n_tr])
    r2 = 1 - ((lin.predict(X[te]) - nb[te]) ** 2).sum() / ((nb[te] - nb[te].mean(0)) ** 2).sum()
    own = LogisticRegression(C=1.0, max_iter=2000).fit(X[:n_tr], y[:n_tr])
    both = LogisticRegression(C=1.0, max_iter=2000).fit(np.c_[X[:n_tr], nl[:n_tr]], y[:n_tr])
    ok = len(np.unique(y[te])) == 2
    return dict(homophily=float((y[src[tr]] == y[dst[tr]]).mean()), homophily_random=float(p ** 2 + (1 - p) ** 2),
                neighbour_label_auc=roc_auc_score(y[te], nl[te]) if ok else np.nan, redundancy_r2=float(r2),
                lr_own_auc=roc_auc_score(y[te], own.predict_proba(X[te])[:, 1]) if ok else np.nan,
                lr_own_plus_neighbours_auc=roc_auc_score(y[te], both.predict_proba(np.c_[X[te], nl[te]])[:, 1]) if ok else np.nan)


# ── one split ───────────────────────────────────────────────────────────────────────────────────
def run_split(task, design, fold, split, cfgs):
    import seed_robustness as S
    G = R.feature_table()
    ids = split['train'] + split['val'] + split['test']
    n_tr, n_va = len(split['train']), len(split['val'])
    tr_idx = list(range(n_tr))
    y = np.array([split['labels'][p] for p in ids], dtype=np.float32)
    role = np.array(['train'] * n_tr + ['val'] * n_va + ['test'] * len(split['test']))
    Cm, _ = clinical_matrix(task, split)
    Cx = np.vstack([Cm['train'], Cm['val'], Cm['test']]).astype(np.float32)   # extended clinical set
    from hnc_popgraph.data.clinical import encode_clinical
    H = pd.concat([encode_clinical('HNPET', harmonized=True)[0], encode_clinical('MAASTRO', harmonized=True)[0]]).loc[ids]
    P = np.c_[H.sex_male.values, np.floor(H.age.fillna(H.age.median()).values / 10),
              H.subsite_oropharynx.values, H.subsite_larynx.values]
    preds, stats = [], []

    def rec(inp, variant, model, prob):
        m = role != 'train'
        preds.append(pd.DataFrame({'inputs': inp, 'variant': variant, 'model': model, 'fold': fold, 'split': role[m],
                                   'patient_id': np.array(ids)[m], 'label': y[m], 'prob': prob[m]}))

    def ens(fn):
        return np.mean([fn(s) for s in range(R.N_SEEDS)], axis=0)

    for inp in INPUTS:
        cfg = cfgs[inp]
        X = S.features(cfg, ids, n_tr, y, G)
        k = int(cfg.split('|')[3][1:])
        rng = np.random.default_rng(1000 + fold)
        graphs = {'ct_features': R.knn_edges(X, tr_idx, k),
                  'clinical_variables': R.knn_edges(Cx, tr_idx, k),
                  'random': random_edges(len(y), tr_idx, k, rng)}
        rec(inp, 'no_graph', 'mlp', ens(lambda s: R.fit_predict('mlp', X, y, tr_idx, graphs['ct_features'], s)))
        for name, ei in graphs.items():
            stats.append(dict(inputs=inp, graph=name, fold=fold, **graph_stats(ei, X, y, n_tr, n_va)))
            for kind in GNN:
                rec(inp, name, kind, ens(lambda s: R.fit_predict(kind, X, y, tr_idx, ei, s)))
        for q in Q_LEVELS:
            ei = informed_edges(graphs['ct_features'], y, tr_idx, q, np.random.default_rng(int(q * 1000) + fold))
            stats.append(dict(inputs=inp, graph=f'informed_q{q:.2f}', fold=fold, **graph_stats(ei, X, y, n_tr, n_va)))
            for kind in GNN:
                rec(inp, f'informed_q{q:.2f}', kind, ens(lambda s: R.fit_predict(kind, X, y, tr_idx, ei, s)))
        ei_p, w_p = phenotype_graph(X, P, len(y))
        rec(inp, 'parisot', 'cheb_K3', ens(lambda s: fit_custom(lambda: Cheb(X.shape[1], 3), X, y, tr_idx, (ei_p, w_p), s)))
        rec(inp, 'parisot', 'cheb_K1', ens(lambda s: fit_custom(lambda: Cheb(X.shape[1], 1), X, y, tr_idx, (ei_p, w_p), s)))
        he = hyperedges(graphs['ct_features'], len(y))
        rec(inp, 'hgnn', 'hgnn', ens(lambda s: fit_custom(lambda: HGNN(X.shape[1]), X, y, tr_idx, (he,), s)))
    return task, design, pd.concat(preds), pd.DataFrame(stats)


def train(n_jobs):
    from joblib import Parallel, delayed
    sel = pd.read_csv(R.OUT / f'{R.PREFIX}_family_selection.csv')
    sel = sel[sel.family == 'graph']
    jobs = []
    for t in TASKS:
        for d in DESIGNS:
            cfgs = {i: sel[(sel.task == t) & (sel.design == d) & (sel.inputs == i)].config.iloc[0] for i in INPUTS}
            jobs += [(t, d, k or 0, s, cfgs) for k, s in R.splits(t, d)]
    res = Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_split)(*j) for j in jobs)
    for t in TASKS:
        for d in DESIGNS:
            pr = pd.concat([p for tt, dd, p, _ in res if (tt, dd) == (t, d)])
            st = pd.concat([s for tt, dd, _, s in res if (tt, dd) == (t, d)])
            pr.to_csv(OUT / f'pred_{t}_{d}.csv.gz', index=False)
            st.assign(task=t, design=d).to_csv(OUT / f'graphstats_{t}_{d}.csv', index=False)


# ── summary ─────────────────────────────────────────────────────────────────────────────────────
def auc_rows(y, P):
    r = rankdata(P, axis=1); n1 = y.sum(); n0 = len(y) - n1
    return (r[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def summarise():
    rng = np.random.default_rng(2026)
    rows = []
    for t in TASKS:
        for d in DESIGNS:
            P = pd.read_csv(OUT / f'pred_{t}_{d}.csv.gz')
            te = P[P.split == 'test'].groupby(['inputs', 'variant', 'model', 'patient_id']).agg(
                label=('label', 'first'), prob=('prob', 'mean')).reset_index()
            for inp in INPUTS:
                x = te[te.inputs == inp]
                M = x.pivot_table(index=['variant', 'model'], columns='patient_id', values='prob')
                y = x.drop_duplicates('patient_id').set_index('patient_id').label.loc[M.columns].values.astype(int)
                BI = []
                while len(BI) < 2000:
                    i = rng.integers(0, len(y), len(y))
                    if 0 < y[i].sum() < len(i): BI.append(i)
                A = dict(zip(M.index, auc_rows(y, M.values)))
                control = {'parisot': ('parisot', 'cheb_K1')}
                for (variant, model) in M.index:
                    if (variant, model) in (('no_graph', 'mlp'), ('parisot', 'cheb_K1')):
                        continue
                    c = control.get(variant, ('no_graph', 'mlp'))
                    a, b = M.loc[(variant, model)].values, M.loc[c].values
                    dd = np.array([auc_rows(y[i], np.vstack([a[i], b[i]])) @ [1, -1] for i in BI])
                    lo90, hi90 = np.percentile(dd, [5, 95])
                    rows.append(dict(task=t, design=d, inputs=inp, variant=variant, model=model, auc=A[(variant, model)],
                                     control_auc=A[c], delta=A[(variant, model)] - A[c],
                                     ci95_lo=np.percentile(dd, 2.5), ci95_hi=np.percentile(dd, 97.5),
                                     equivalent=(lo90 > -0.05) and (hi90 < 0.05), better=np.percentile(dd, 2.5) > 0))
    D = pd.DataFrame(rows)
    D.to_csv(OUT / 'graph_variants.csv', index=False)
    S = pd.concat([pd.read_csv(OUT / f'graphstats_{t}_{d}.csv') for t in TASKS for d in DESIGNS])
    S.to_csv(OUT / 'graph_statistics.csv', index=False)
    print(S.groupby(['task', 'graph'])[['homophily', 'homophily_random', 'neighbour_label_auc', 'redundancy_r2',
                                        'lr_own_auc', 'lr_own_plus_neighbours_auc']].mean().round(3).to_string())
    print(D.groupby(['task', 'variant']).delta.agg(['median', 'min', 'max']).round(3).to_string())
    print(D.groupby('variant')[['equivalent', 'better']].mean().round(2).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_jobs', type=int, default=4)
    ap.add_argument('--summarise', action='store_true')
    a = ap.parse_args()
    summarise() if a.summarise else train(a.n_jobs)
