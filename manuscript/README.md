# Manuscript (target journal: *Radiological Physics and Technology*)

*Graph neural networks for CT-based outcome prediction in head and neck cancer: does the patient graph matter? A matched comparison with and without the graph.*

| Path | Content |
|---|---|
| `main.tex` | manuscript (Springer Nature `sn-jnl`, journal format: single column, double spaced, line numbered, Vancouver references) |
| `supplementary.tex` | supplementary material: supplementary tables, figures, notes and the reporting checklists |
| `title_page.tex`, `cover_letter.tex` | separate submission files |
| `fig2_standalone.tex` | builds Fig. 2 (TikZ source `figures/Fig2.tex`) as a separate PDF |
| `figures/`, `tables/` | figures and tables used by the manuscript (edited for the journal; these are the authoritative versions) |
| `submission/RPT/` | **ready-to-upload package for Radiological Physics and Technology**: single-file `main.tex`, Fig1–Fig6, title page, cover letter, `ESM_1.pdf`, checklist, novel points; see `SUBMISSION_GUIDE.md` (built by `scripts/make_submission.py`) |
| `RPT_Submission_Checklist.xlsx`, `Novel_Scientific_Points.txt` | journal checklist (filled in) and the 3–5 points asked for at submission |
| `submission_figures/` | Fig1–Fig6 in main-text order as vector PDF and 600 dpi TIFF (LZW) for upload: 1 CT, 2 method, 3 forest plot, 4 calibration and risk groups, 5 AUC vs CNN, 6 all graph models |
| `manuscript_overleaf.zip` | Overleaf bundle (main, supplement, title page, cover letter, figures, tables); tested to compile from a clean unzip |
| `scripts/make_revision_tables.py`, `scripts/make_clinical_figures.py` | revision tables, forest/grid/risk figures and their number files |
| `scripts/make_assets.py` | regenerates figures, tables and `numbers.tex` from `../outputs/` into `generated/` |
| `scripts/make_checklists.py` | regenerates the checklist tables into `generated/tables/` |
| `scripts/make_report.py` | writes `report/popgraph_report.{docx,pdf}` and `report/REPORT.md` |
| `generated/` | raw script output; never overwrites the manuscript's own `figures/` and `tables/` |
| `report/` | study report |

## Compile
Overleaf: upload `manuscript_overleaf.zip`; `main.tex` is the main document (pdfLaTeX → BibTeX → pdfLaTeX ×2).
Locally: `tectonic main.tex`, and likewise for `supplementary.tex`, `title_page.tex`, `cover_letter.tex`.

## After a re-run of the analysis
Run the pipeline (see the repository README), then
```bash
python manuscript/scripts/make_assets.py
```
copy `generated/tables/numbers.tex` to `tables/numbers.tex` (every number in the text updates), and
compare the other files in `generated/` with the edited versions in `figures/` and `tables/`.

The files submitted earlier to the Arabian Journal for Science and Engineering are archived in `../archive/AJSE-S-26-20070/`.
