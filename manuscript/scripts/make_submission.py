"""Build the Editorial Manager upload package for Radiological Physics and Technology.

Editorial Manager does not accept subfolders, so main.tex is flattened into one file:
every \\input{tables/...} is pasted in, the TikZ figure is replaced by its standalone PDF, and the
figure files are renamed Fig1..Fig6 in the order they appear in the text.

Run from the manuscript folder after main.tex, supplementary.tex, title_page.tex, cover_letter.tex
and fig2_standalone.tex have been compiled (tectonic or pdflatex + bibtex):
    python scripts/make_submission.py
Writes submission/RPT/.
"""
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / 'submission' / 'RPT'

# figure file used in main.tex -> name of the upload file (main-text order)
FIGMAP = {
    'Fig1.pdf': 'Fig1.pdf',
    'fig_dev.pdf': 'Fig3.pdf',
    'fig_forest.pdf': 'Fig4.pdf',
    'fig_riskgroups.pdf': 'Fig5.pdf',
    'fig_calibration.pdf': 'Fig6.pdf',
    'fig_compare.pdf': 'Fig7.pdf',
}


def inline_inputs(text):
    def repl(m):
        name = m.group(1)
        if name.startswith('figures/'):
            raise ValueError(name)
        body = (HERE / f'{name}.tex').read_text()
        return f'% ---- begin {name}.tex ----\n{inline_inputs(body).rstrip()}\n% ---- end {name}.tex ----\n'
    return re.sub(r'\\input\{(tables/[^}]+)\}', repl, text)


def main():
    guide = (OUT / 'SUBMISSION_GUIDE.md').read_text() if (OUT / 'SUBMISSION_GUIDE.md').exists() else None
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    if guide is not None:
        (OUT / 'SUBMISSION_GUIDE.md').write_text(guide)

    tex = (HERE / 'main.tex').read_text()
    tex = tex.replace(r'\resizebox{\textwidth}{!}{\input{figures/Fig2}}',
                      r'\includegraphics[width=\textwidth]{Fig2.pdf}')
    tex = tex.replace(r'\graphicspath{{figures/}}', '% figures are in the same folder as this file')
    # rename figure files in one pass so that Fig3.pdf -> Fig5.pdf does not collide with fig_forest -> Fig3
    tex = re.sub(r'(\\includegraphics\[[^]]*\]\{)([^}]+)\}',
                 lambda m: m.group(1) + FIGMAP.get(m.group(2), m.group(2)) + '}', tex)
    tex = inline_inputs(tex)
    tex = ('% Single-file version of manuscript/main.tex for Editorial Manager (no subfolders).\n'
           '% Built by manuscript/scripts/make_submission.py; the text is identical to the normal build.\n' + tex)
    (OUT / 'main.tex').write_text(tex)

    for src, dst in FIGMAP.items():
        shutil.copy(HERE / 'figures' / src, OUT / dst)
    shutil.copy(HERE / 'submission_figures' / 'Fig2.pdf', OUT / 'Fig2.pdf')
    for f in ['references.bib', 'sn-jnl.cls', 'sn-vancouver-num.bst']:
        shutil.copy(HERE / f, OUT / f)

    # compile the flattened file to check it and to provide the .bbl
    subprocess.run(['tectonic', '--keep-intermediates', 'main.tex'], cwd=OUT, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for f in OUT.iterdir():
        if f.suffix in {'.aux', '.log', '.blg', '.out'}:
            f.unlink()
    (OUT / 'main.pdf').rename(OUT / 'Manuscript_reference_build.pdf')

    shutil.copy(HERE / 'title_page.pdf', OUT / 'Title_page.pdf')
    shutil.copy(HERE / 'title_page.tex', OUT / 'Title_page.tex')
    shutil.copy(HERE / 'cover_letter.pdf', OUT / 'Cover_letter.pdf')
    shutil.copy(HERE / 'supplementary.pdf', OUT / 'ESM_1.pdf')
    shutil.copy(HERE / 'RPT_Submission_Checklist.xlsx', OUT / 'RPT_Submission_Checklist.xlsx')
    shutil.copy(HERE / 'Novel_Scientific_Points.txt', OUT / 'Novel_Scientific_Points.txt')
    print('written to', OUT)
    for f in sorted(OUT.iterdir()):
        print(f'  {f.name:36s} {f.stat().st_size / 1024:8.0f} kB')


if __name__ == '__main__':
    main()
