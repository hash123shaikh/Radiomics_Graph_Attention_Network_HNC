"""Write every table of the study as CSV, from the saved results (no retraining).

    python reporting/make_tables.py

Writes tables/<name>.csv:
  table1_patients            characteristics of the 294 development and 137 external test patients
  table2_models              the models that are compared
  table3_graph_vs_no_graph   external AUC of the selected graph and no-graph models, with equivalence test
  table4_risk_groups         events / patients in low, intermediate and high predicted risk groups
  table5_external_auc        external AUC of all models next to the published CNN
  table6_graph_sources       graph statistics and graph-minus-control AUC for every graph source
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

import common as C


def save(df, name):
    C.TABLES.mkdir(exist_ok=True)
    df.to_csv(C.TABLES / f'{name}.csv', index=False)
    print('written', C.TABLES / f'{name}.csv', df.shape)


def p_value(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}' if p < 0.01 else f'{p:.2f}'


# ── Table 1 ─────────────────────────────────────────────────────────────────────────────────────
def table1_patients():
    from hnc_popgraph.data import clinical as K
    dev, test = set(), set()
    for f in glob.glob(str(C.config.SPLITS_DIR / 'MATEUS_COHORT_*.json')):
        d = json.load(open(f))
        dev |= set(d['train']) | set(d['val'])
        test |= set(d['test'])
    h = K.load_clinical('HNPET'); h = h[h.patient_id.isin(dev)]
    m = K.load_clinical('MAASTRO'); m = m[m.patient_id.isin(test)]
    t_map = lambda s: {'T1': 'T1', 'T2': 'T2', 'T3': 'T3'}.get(s, 'T4' if str(s).startswith('T4') else 'Unknown')
    n_map = lambda s: ('N0' if s == 'N0' else 'N1' if s == 'N1' else 'N2' if str(s).startswith('N2')
                       else 'N3' if str(s).startswith('N3') else 'Unknown')
    df = pd.concat([
        pd.DataFrame({'id': h.patient_id, 'age': h['Age'].astype(float),
                      'sex': h['Sex'].str.upper().map({'M': 'Male', 'F': 'Female'}),
                      'site': h['Primary Site'].str.capitalize().replace({'Unknown': 'Unknown primary'}),
                      't': h['T-stage'].map(t_map), 'n': h['N-stage'].map(n_map),
                      'hpv': h['HPV status'].map({'+': 'Positive', '-': 'Negative'}).fillna('Unknown'), 'cohort': 'dev'}),
        pd.DataFrame({'id': m.patient_id, 'age': m['age'].astype(float), 'sex': m['sex'].str.capitalize(),
                      'site': m['tumor_subsite'].str.capitalize(), 't': m['tstage'].map(lambda v: f'T{int(v)}'),
                      'n': m['nstage'].map(lambda v: f'N{int(v)}'), 'hpv': m['hpv_status'].str.capitalize().fillna('Unknown'),
                      'cohort': 'test'})], ignore_index=True)
    B = pd.read_csv(C.config.TUMOUR_BURDEN_CSV, dtype={'patient_id': str}).set_index('patient_id')
    df['vol'] = df['id'].map(B['vol_total']) / 1000.0
    df['nodal'] = df['id'].map(B['n_nodal_gtv']).fillna(0).gt(0).map({True: 'Yes', False: 'No'})
    groups = {'dev': df[df.cohort == 'dev'], 'test': df[df.cohort == 'test'], 'all': df}
    N = {k: len(v) for k, v in groups.items()}
    rows = []

    def cont(label, col, fmt):
        cells = []
        for k in ('dev', 'test', 'all'):
            q1, q2, q3 = np.percentile(groups[k][col].dropna(), [25, 50, 75])
            cells.append(f'{q2:{fmt}} ({q1:{fmt}}-{q3:{fmt}})')
        p = stats.mannwhitneyu(groups['dev'][col].dropna(), groups['test'][col].dropna()).pvalue
        rows.append([label, *cells, p_value(p)])

    def cat(label, col, order):
        tab = pd.crosstab(df[col], df.cohort).reindex(order).fillna(0).astype(int)
        p = stats.chi2_contingency(tab[tab.sum(axis=1) > 0].values)[1]
        rows.append([label + ', n (%)', '', '', '', p_value(p)])
        for c in order:
            nd, nt = int(tab.loc[c, 'dev']), int(tab.loc[c, 'test'])
            rows.append([f'  {c}', f'{nd} ({100 * nd / N["dev"]:.1f})', f'{nt} ({100 * nt / N["test"]:.1f})',
                         f'{nd + nt} ({100 * (nd + nt) / N["all"]:.1f})', ''])
        assert tab['dev'].sum() == N['dev'] and tab['test'].sum() == N['test'], label

    cont('Age (years), median (IQR)', 'age', '.0f')
    cat('Sex', 'sex', ['Male', 'Female'])
    cat('Primary site', 'site', ['Oropharynx', 'Larynx', 'Hypopharynx', 'Nasopharynx', 'Unknown primary'])
    cat('T category', 't', ['T1', 'T2', 'T3', 'T4', 'Unknown'])
    cat('N category', 'n', ['N0', 'N1', 'N2', 'N3'])
    cat('HPV status', 'hpv', ['Positive', 'Negative', 'Unknown'])
    cat('Separately contoured nodal GTV', 'nodal', ['Yes', 'No'])
    cont('Tumour volume, primary + nodal GTV (cm3), median (IQR)', 'vol', '.1f')
    ev = pd.read_csv(C.config.OUTPUT_DIR / 'results' / 'cohort_summary.csv')
    rows.append(['Events / evaluable patients', '', '', '', ''])
    for t in C.TASKS:
        r = ev[ev.task == t].set_index('cohort')
        d, x = r.loc['HNPET'], r.loc['MAASTRO']
        p = stats.chi2_contingency([[d.events, d.patients - d.events], [x.events, x.patients - x.events]])[1]
        e, n = int(d.events + x.events), int(d.patients + x.patients)
        rows.append([f'  {C.TFULL[t]}', f'{int(d.events)}/{int(d.patients)} ({100 * d.events / d.patients:.1f})',
                     f'{int(x.events)}/{int(x.patients)} ({100 * x.events / x.patients:.1f})',
                     f'{e}/{n} ({100 * e / n:.1f})', p_value(p)])
    cols = ['characteristic', f'development (n = {N["dev"]})', f'external test (n = {N["test"]})', f'total (n = {N["all"]})', 'p']
    save(pd.DataFrame(rows, columns=cols), 'table1_patients')


# ── Table 2 ─────────────────────────────────────────────────────────────────────────────────────
def table2_models():
    save(pd.DataFrame([
        ['Index model', 'Graph neural network (GCN, GraphSAGE or GAT)', '2-8 selected radiomic features, with or without clinical variables',
         'Each patient is linked to its 5-20 most similar training patients; two message-passing layers'],
        ['Matched control', 'Multilayer perceptron (no-graph model)', 'Identical to the graph model',
         'Same architecture and training without patient links'],
        ['Deep learning benchmark', 'Published CNN', 'Axial CT slice through the largest tumour area, with or without clinical variables',
         'AUC taken from the original report'],
        ['Conventional machine learning', 'Logistic regression (L2) or random forest', 'Radiomic features and extended clinical variables',
         'Tuned and selected like the graph model'],
        ['Clinical baseline', 'Logistic regression', 'Tumour volume (primary + nodal GTV)', 'No tuning'],
        ['Clinical baseline', 'Logistic regression', 'Extended clinical variables', 'No tuning'],
        ['Clinical baseline', 'Logistic regression', 'Tumour volume + extended clinical variables', 'No tuning'],
    ], columns=['role', 'model', 'input', 'description']), 'table2_models')


# ── Table 3 ─────────────────────────────────────────────────────────────────────────────────────
def table3_graph_vs_no_graph():
    E = pd.read_csv(C.EV / 'equivalence.csv')
    P = pd.read_csv(C.PG / f'{C.PREFIX}_graph_vs_mlp_paired.csv')
    rows = []
    for t in C.TASKS:
        for d in C.DESIGNS:
            for i in C.INPUTS + ['clinical']:
                e = E[(E.task == t) & (E.design == d) & (E.inputs == i)].iloc[0]
                q = P[(P.task == t) & (P.design == d) & (P.inputs == i)].iloc[0]
                rows.append([C.TFULL[t], C.DNAME[d], C.INAME[i], f'{q.graph_test:.2f}', f'{q.mlp_test:.2f}',
                             *[f'{v:+.3f}' for v in (e.delta, e.ci95_lo, e.ci95_hi, e.ci90_lo, e.ci90_hi)],
                             'yes' if e.equivalent else 'no'])
    save(pd.DataFrame(rows, columns=['endpoint', 'design', 'inputs', 'graph_auc', 'no_graph_auc', 'delta_auc',
                                     'ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi', 'equivalent_within_0.05']),
         'table3_graph_vs_no_graph')


# ── Table 4 ─────────────────────────────────────────────────────────────────────────────────────
def table4_risk_groups():
    D, _ = C.risk_groups()
    rows = []
    for _, r in D.iterrows():
        cell = lambda n, e: f'{e}/{n} ({100 * e / n:.0f}%)' if n else '0/0'
        rows.append([C.TFULL[r.task], 'graph (GNN)' if r.model == 'graph' else 'no graph (MLP)',
                     cell(r.low_n, r.low_events), cell(r.intermediate_n, r.intermediate_events),
                     cell(r.high_n, r.high_events), cell(r.all_n, r.all_events),
                     f'{100 * r.agreement:.0f}%', f'{r.spearman:.2f}'])
    save(pd.DataFrame(rows, columns=['endpoint', 'model', 'low_risk', 'intermediate_risk', 'high_risk', 'all',
                                     'same_group_both_models', 'spearman_between_models']), 'table4_risk_groups')


# ── Table 5 ─────────────────────────────────────────────────────────────────────────────────────
def table5_external_auc():
    F, CV, B = C.family_selection(), C.conventional_selected(), C.simple_baselines()

    def fmt(r, d):
        return (f'{r.ours:.2f} ({r.fold_min:.2f}-{r.fold_max:.2f})' if d == 'MATEUS_CV'
                else f'{r.ours:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]')
    rows = []
    for t in C.TASKS:
        for d in C.DESIGNS:
            for i in C.INPUTS:
                g = F[(F.task == t) & (F.design == d) & (F.inputs == i) & (F.family == 'graph')].iloc[0]
                m = F[(F.task == t) & (F.design == d) & (F.inputs == i) & (F.family == 'mlp')].iloc[0]
                c = CV[(CV.task == t) & (CV.design == d) & (CV.inputs == i)].iloc[0]
                vol = B[(B.task == t) & (B.design == d) &
                        (B.model == ('GTV volume' if i == 'imaging' else 'GTV volume + clinical (extended)'))].external_auc.iloc[0]
                rows.append([C.TFULL[t], C.DNAME[d], C.INAME[i], f'{C.CNN_AUC[(d, i)][t]:.2f}', fmt(g, d), fmt(m, d),
                             fmt(c, d), f'{vol:.2f}', 'yes' if g.ours > C.CNN_AUC[(d, i)][t] else 'no'])
    save(pd.DataFrame(rows, columns=['endpoint', 'design', 'inputs', 'published_cnn', 'graph_model', 'no_graph_model',
                                     'logistic_or_rf', 'tumour_volume', 'graph_above_cnn']), 'table5_external_auc')


# ── Table 6 ─────────────────────────────────────────────────────────────────────────────────────
def table6_graph_sources():
    V, M = C.mechanism()
    order = ['ct_features', 'clinical_variables', 'random', 'parisot', 'hgnn'] + sorted(g for g in M.graph.unique() if g.startswith('informed'))
    rows = []
    for g in order:
        x, v = M[M.graph == g], V[V.variant == g]
        name = C.GRAPH_NAMES[g] if g in C.GRAPH_NAMES else f"Informed links, {float(g.split('q')[1]) * 100:.0f}% (simulation)"
        st = lambda c: f'{x[c].median():.3f}' if c in x and x[c].notna().any() else ''
        rows.append([name, st('excess_homophily'), st('neighbour_label_auc'), st('redundancy_r2'), st('added_info'),
                     f'{v.delta.median():+.3f} ({v.delta.min():+.3f} to {v.delta.max():+.3f})',
                     f'{100 * v.equivalent.mean():.0f}%', f'{100 * v.better.mean():.0f}%'])
    save(pd.DataFrame(rows, columns=['graph', 'excess_homophily', 'neighbour_label_auc', 'redundancy_r2', 'added_information',
                                     'auc_difference_median_range', 'equivalent', 'graph_better']), 'table6_graph_sources')


if __name__ == '__main__':
    table1_patients()
    table2_models()
    table3_graph_vs_no_graph()
    table4_risk_groups()
    table5_external_auc()
    table6_graph_sources()
