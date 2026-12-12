# Submission to *Radiological Physics and Technology* (Editorial Manager: https://www.editorialmanager.com/rpte)

Built by `manuscript/scripts/make_submission.py`. Every file below is ready to upload; nothing needs editing.

## Files and Editorial Manager item types

| File | Upload as (item type) |
|---|---|
| `main.tex` | Manuscript (LaTeX source, single file) |
| `Fig1.pdf` … `Fig7.pdf` | Figure (one item per figure, in this order) |
| `references.bib`, `main.bbl`, `sn-jnl.cls`, `sn-vancouver-num.bst` | LaTeX supplementary files (needed to build the PDF) |
| `Title_page.pdf` | Title page |
| `ESM_1.pdf` | Electronic Supplementary Material (supplementary material) |
| `RPT_Submission_Checklist.xlsx` | Supplementary Material (only for review), as the journal requires |
| `Cover_letter.pdf` | Cover letter |
| `Manuscript_reference_build.pdf` | Not uploaded. Use it to check that the PDF Editorial Manager builds looks the same |

If Editorial Manager will not build from LaTeX, upload `Manuscript_reference_build.pdf` as the manuscript
and keep `main.tex` and the other LaTeX files as source files (the journal requires editable sources).

## Metadata fields

* **Article type:** Research Article
* **Title (17 words):** Graph neural networks for CT-based outcome prediction in head and neck cancer: does the patient graph matter?
* **Running title:** Patient-similarity graphs for head and neck cancer outcome
* **Keywords (6):** Head and neck cancer; Radiomics; Graph neural network; Outcome prediction; External validation; Radiotherapy
* **Abstract:** copy from `Manuscript_reference_build.pdf` (about 245 words, structured)
* **Novel Scientific Points:** copy the five lines from `Novel_Scientific_Points.txt` (each under 100 characters)
* **Funding:** none
* **Suggested reviewers:** the four in the cover letter, with the e-mail addresses given there
* **Author comments (optional):** mention that the code is public and that every number is reproducible

## Requirements checked against the journal guidelines (12 December 2026)

| Requirement | Limit | This manuscript |
|---|---|---|
| Title | ≤ 20 words, no uncommon abbreviations | 17 words; only CT |
| Abstract | ≤ 250 words, no references | about 245 words |
| Keywords | 4–6 | 6 |
| Main text (incl. acknowledgements and declarations) | ≤ 4000 words | about 3150 |
| References | ≤ 50, Vancouver, numbered in square brackets, with DOI links | 34 |
| Figures + tables | ≤ 14 | 12 (5 tables, 7 figures) |
| Layout | single column, double spacing, consecutive line numbers | yes |
| Sections | Introduction, Materials and methods, Results, Discussion, Conclusions, Declarations, References | yes |
| Declarations before references | competing interests, ethics, data availability | yes, plus funding, consent, AI use, contributions, code |
| Use of a large language model | described in Methods | yes (Section 2.7) and in Declarations |
| Figures | named Fig1…, fonts embedded, ≥ 600 dpi for raster | vector PDF with embedded fonts; 600 dpi TIFF in `manuscript/submission_figures/` |
| Supplementary file | named ESM, with title, journal, author, affiliation, e-mail | `ESM_1.pdf` |
| Checklist | RPT Submission Checklist (xlsx) | filled in |
