"""Highlight results in Table 5 (tables/table_main.tex).

  bold      the highest AUC in each row (ties: all maxima)
  shading   the graph-model cell where the graph model's AUC exceeds that of the published CNN

Columns of each data row: design, inputs, CNN, graph, no graph, logistic/RF, volume. Idempotent.

    python manuscript/scripts/highlight_table_main.py
"""
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / 'tables' / 'table_main.tex'
NUM = re.compile(r'^\s*(\d\.\d\d)')


def main():
    s = P.read_text()
    if '\\cellcolor{tabwin}' in s:
        print('already highlighted'); return
    out, n_win = [], 0
    for line in s.split('\n'):
        _l = line.rstrip(); _l = _l[:-2] if _l.endswith('\\\\') else _l; cells = [c.strip() for c in _l.split('&')]
        if len(cells) == 7 and all(NUM.match(c) for c in cells[2:]):
            vals = [float(NUM.match(c).group(1)) for c in cells[2:]]
            best = max(vals)
            new = cells[:2]
            for k, (c, v) in enumerate(zip(cells[2:], vals)):
                m = NUM.match(c)
                c = c[:m.start(1)] + f'\\textbf{{{m.group(1)}}}' + c[m.end(1):] if v == best else c
                if k == 1 and v > vals[0]:
                    c = '\\cellcolor{tabwin}' + c
                    n_win += 1
                new.append(c)
            line = ' & '.join(new) + ' \\\\'
        out.append(line)
    s = '\n'.join(out)
    s = s.replace('5-fold CV: mean (range) of the five per-fold AUCs;',
                  'Bold, highest AUC in the row; shaded, graph model above the published CNN. 5-fold CV: mean (range) of the five per-fold AUCs;', 1)
    P.write_text(s)
    print(f'highlighted; graph above CNN in {n_win} rows')


if __name__ == '__main__':
    main()
