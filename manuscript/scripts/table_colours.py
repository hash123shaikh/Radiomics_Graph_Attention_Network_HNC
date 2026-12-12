"""Colour the header rows of every table: dark-teal background with white text.

Rows between \\toprule and the first \\midrule get \\rowcolor{tabhead}, and every cell is set in white.
Header \\cmidrule lines are dropped (they are not visible on a dark background). Idempotent.

    python manuscript/scripts/table_colours.py            # all files in manuscript/tables
    python manuscript/scripts/table_colours.py FILE ...   # selected files
"""
import re
import sys
from pathlib import Path

TABLES = Path(__file__).resolve().parents[1] / 'tables'


def split_cells(row):
    cells, depth, cur = [], 0, ''
    i = 0
    while i < len(row):
        ch = row[i]
        if ch == '\\' and i + 1 < len(row):
            cur += row[i:i + 2]; i += 2; continue
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
        if ch == '&' and depth == 0:
            cells.append(cur); cur = ''
        else:
            cur += ch
        i += 1
    cells.append(cur)
    return cells


def colour_header(block):
    out = []
    for line in block.split('\n'):
        s = line.strip()
        if not s or s.startswith('%'):
            out.append(line); continue
        if s.startswith('\\cmidrule'):
            continue
        if s.endswith('\\\\'):
            row = s[:-2]
            cells = []
            for c in split_cells(row):
                c = c.strip()
                m = re.match(r'\\multicolumn\{([^}]*)\}\{([^}]*)\}\{', c)
                if m:
                    c = c[:m.end()] + '\\color{white}' + c[m.end():]
                elif c:
                    c = '\\color{white}' + c
                cells.append(c)
            out.append('\\rowcolor{tabhead}' + ' & '.join(cells) + ' \\\\')
        else:
            out.append(line)
    return '\n'.join(out)


def colour(tex):
    if '\\rowcolor{tabhead}' in tex:
        return tex
    def repl(m):
        return m.group(1) + colour_header(m.group(2)) + m.group(3)
    return re.sub(r'(\\toprule\n)(.*?)(\n\\midrule)', repl, tex, count=1, flags=re.S)


def main(paths):
    for p in paths:
        p = Path(p)
        s = p.read_text()
        if '\\toprule' not in s:
            continue
        t = colour(s)
        if t != s:
            p.write_text(t)
            print('coloured', p.name)


if __name__ == '__main__':
    main(sys.argv[1:] or sorted(TABLES.glob('*.tex')))
