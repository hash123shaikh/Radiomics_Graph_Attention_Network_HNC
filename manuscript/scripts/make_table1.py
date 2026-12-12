"""Table 1: characteristics of the 431 analysed patients (294 development, 137 external test).

Every categorical variable lists all categories, including 'unknown', so that the counts of each
variable add up to the column total. p values compare the two cohorts (chi-squared test for
categorical variables, Mann-Whitney U test for continuous ones).

    python manuscript/scripts/make_table1.py   ->  manuscript/tables/table_cohort.tex
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from hnc_popgraph.data import clinical as C

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'manuscript' / 'tables' / 'table_cohort.tex'


def analysed_ids():
    dev, test = set(), set()
    for f in glob.glob(str(ROOT / 'outputs' / 'splits' / 'MATEUS_COHORT_*.json')):
        d = json.load(open(f))
        dev |= set(d['train']) | set(d['val'])
        test |= set(d['test'])
    return dev, test


def harmonise():
    dev, test = analysed_ids()
    h = C.load_clinical('HNPET')
    h = h[h.patient_id.isin(dev)]
    m = C.load_clinical('MAASTRO')
    m = m[m.patient_id.isin(test)]
    t_map = lambda s: {'T1': 'T1', 'T2': 'T2', 'T3': 'T3'}.get(s, 'T4' if str(s).startswith('T4') else 'Unknown')
    n_map = lambda s: 'N0' if s == 'N0' else 'N1' if s == 'N1' else 'N2' if str(s).startswith('N2') else 'N3' if str(s).startswith('N3') else 'Unknown'
    hd = pd.DataFrame({
        'id': h.patient_id, 'age': h['Age'].astype(float),
        'sex': h['Sex'].str.upper().map({'M': 'Male', 'F': 'Female'}),
        'site': h['Primary Site'].str.capitalize().replace({'Unknown': 'Unknown primary'}),
        't': h['T-stage'].map(t_map), 'n': h['N-stage'].map(n_map),
        'hpv': h['HPV status'].map({'+': 'Positive', '-': 'Negative'}).fillna('Unknown'),
        'cohort': 'dev'})
    md = pd.DataFrame({
        'id': m.patient_id, 'age': m['age'].astype(float),
        'sex': m['sex'].str.capitalize(), 'site': m['tumor_subsite'].str.capitalize(),
        't': m['tstage'].map(lambda v: f'T{int(v)}'), 'n': m['nstage'].map(lambda v: f'N{int(v)}'),
        'hpv': m['hpv_status'].str.capitalize().fillna('Unknown'), 'cohort': 'test'})
    df = pd.concat([hd, md], ignore_index=True)
    b = pd.read_csv(ROOT / 'outputs' / 'features' / 'tumour_burden.csv', dtype={'patient_id': str})
    b = b.set_index('patient_id')
    df['vol'] = df['id'].map(b['vol_total']) / 1000.0
    df['nodal'] = df['id'].map(b['n_nodal_gtv']).fillna(0).gt(0).map({True: 'Yes', False: 'No'})
    return df


def pct(n, N):
    return f'{n} ({100 * n / N:.1f})'


def main():
    df = harmonise()
    groups = {'dev': df[df.cohort == 'dev'], 'test': df[df.cohort == 'test'], 'all': df}
    N = {k: len(v) for k, v in groups.items()}
    assert N['dev'] == 294 and N['test'] == 137, N
    rows = []

    def cont(label, col, unit):
        vals = []
        for k in ('dev', 'test', 'all'):
            x = groups[k][col].dropna()
            q1, q2, q3 = np.percentile(x, [25, 50, 75])
            vals.append(f'{q2:.0f} ({q1:.0f}--{q3:.0f})' if unit == 'yr' else f'{q2:.1f} ({q1:.1f}--{q3:.1f})')
        p = stats.mannwhitneyu(groups['dev'][col].dropna(), groups['test'][col].dropna()).pvalue
        rows.append(('row', label, *vals, p))

    def cat(label, col, order):
        tab = pd.crosstab(df[col], df.cohort).reindex(order).fillna(0).astype(int)
        p = stats.chi2_contingency(tab[(tab.sum(axis=1) > 0)].values)[1]
        rows.append(('group', label, None, None, None, p))
        for c in order:
            nd, nt = int(tab.loc[c, 'dev']), int(tab.loc[c, 'test'])
            rows.append(('sub', c, pct(nd, N['dev']), pct(nt, N['test']), pct(nd + nt, N['all']), None))
        for k in ('dev', 'test'):
            assert tab[k].sum() == N[k], (label, k, tab[k].sum())

    cont('Age, years, median (IQR)', 'age', 'yr')
    cat('Sex', 'sex', ['Male', 'Female'])
    cat('Primary tumour site', 'site', ['Oropharynx', 'Larynx', 'Hypopharynx', 'Nasopharynx', 'Unknown primary'])
    cat('T category', 't', ['T1', 'T2', 'T3', 'T4', 'Unknown'])
    cat('N category', 'n', ['N0', 'N1', 'N2', 'N3'])
    cat('HPV status', 'hpv', ['Positive', 'Negative', 'Unknown'])
    cat('Separate nodal GTV contoured', 'nodal', ['Yes', 'No'])
    cont('Tumour volume$^{b}$, cm$^3$, median (IQR)', 'vol', 'cm3')

    def fmt_p(p):
        if p is None:
            return ''
        return '$<$0.001' if p < 0.001 else f'{p:.3f}' if p < 0.01 else f'{p:.2f}'

    ev = pd.read_csv(ROOT / 'results' / 'cohort_summary.csv')
    lines = []
    for kind, label, a, b_, c, p in rows:
        if kind == 'group':
            lines.append(f'\\grouprowp{{{label}, n (\\%)}}{{{fmt_p(p)}}}')
        elif kind == 'sub':
            lines.append(f'\\sub{{{label}}} & {a} & {b_} & {c} & \\\\')
        else:
            lines.append(f'\\tabh{{{label}}} & {a} & {b_} & {c} & {fmt_p(p)} \\\\')
    lines.append('\\grouprowp{Outcome events, events / evaluable patients (\\%)$^{a}$}{}')
    names = {'LR': 'Locoregional recurrence, 2 years', 'DM': 'Distant metastasis, 2 years',
             'OS': 'Death, 4 years'}
    for task in ('LR', 'DM', 'OS'):
        r = ev[ev.task == task].set_index('cohort')
        d, t = r.loc['HNPET'], r.loc['MAASTRO']
        tot_e, tot_n = int(d.events + t.events), int(d.patients + t.patients)
        cells = [f'{int(x.events)} / {int(x.patients)} ({100 * x.events / x.patients:.1f})' for x in (d, t)]
        p = stats.chi2_contingency([[d.events, d.patients - d.events], [t.events, t.patients - t.events]])[1]
        lines.append(f'\\sub{{{names[task]}}} & {cells[0]} & {cells[1]} & {tot_e} / {tot_n} ({100 * tot_e / tot_n:.1f}) & {fmt_p(p)} \\\\')

    body = '\n'.join(lines)
    tex = rf"""% Table 1, generated by manuscript/scripts/make_table1.py from the clinical data of the 431 analysed patients.
\begin{{table}}[!tp]
\centering
\begin{{widetab}}
\caption{{Characteristics of the {N['all']} patients analysed. The development cohort was used for model training and validation, and the external cohort only for testing}}\label{{tab:cohort}}
\tabsetup\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabularx}}{{\linewidth}}{{J P{{2.45cm}} P{{2.45cm}} P{{2.3cm}} P{{1.15cm}}}}
\toprule
\rowcolor{{tabhead}}\color{{white}}\tabh{{Characteristic}} & \color{{white}}\tabh{{Development}} & \color{{white}}\tabh{{External test}} & \color{{white}}\tabh{{Total}} & \color{{white}}\tabh{{\textit{{p}}}} \\
\rowcolor{{tabhead}}\color{{white}}\footnotesize & \color{{white}}\footnotesize HN-PET-CT, Canada & \color{{white}}\footnotesize HN1, the Netherlands & \color{{white}}\footnotesize & \color{{white}}\footnotesize \\
\rowcolor{{tabhead}}\color{{white}}\footnotesize & \color{{white}}\footnotesize 4 centres, n = {N['dev']} & \color{{white}}\footnotesize 1 centre, n = {N['test']} & \color{{white}}\footnotesize n = {N['all']} & \color{{white}}\footnotesize \\
\midrule
{body}
\botrule
\end{{tabularx}}
\tabnote{{Values are n (\%) unless stated otherwise; for every variable the categories add up to the cohort total. \textit{{p}} values compare the two cohorts (Mann--Whitney U test for continuous and chi-squared test for categorical variables). GTV, gross tumour volume; HPV, human papillomavirus; IQR, interquartile range. $^{{a}}$Patients with an event within the time horizon or event-free follow-up reaching it; the remaining patients were censored earlier and are not evaluable for that endpoint. $^{{b}}$Primary and nodal GTV together.}}
\end{{widetab}}
\end{{table}}
"""
    OUT.write_text(tex)
    print('written', OUT)
    print(body)


if __name__ == '__main__':
    main()
