# Graph neural networks for CT-based outcome prediction in head and neck cancer: does the patient graph matter?

This repository contains the complete code for a study that asks one question: **does linking similar
patients in a graph improve outcome prediction from CT radiomics?**

Each patient's tumour (primary and nodal GTV) is described by radiomic features from the planning CT.
Every patient is linked to the most similar training patients, and a graph neural network (GCN, GraphSAGE
or GAT) predicts **locoregional recurrence** and **distant metastasis within 2 years** and **death within
4 years**. To measure what the graph itself adds, every graph model is compared with the **identical
network without the patient links** (a multilayer perceptron, MLP), trained on the same data in the same way.

Data: 294 patients from four Canadian centres (development) and 137 patients from MAASTRO Clinic
(external test), both public on The Cancer Imaging Archive.

**Main finding.** The graph and no-graph models were equivalent within ±0.05 AUC in 14 of 18
comparisons, gave almost the same risk to each patient (Spearman 0.96–0.97) and placed 81–88% of test
patients in the same low / intermediate / high risk group.

**Why, and when a graph could help.** Links built from CT features connect patients whose features
already say the same thing, so the neighbours add no outcome information (step 10). Graphs from clinical
variables, random links and two published graph methods behaved the same way. In a controlled experiment
the graph began to help only once links carried information the patient's own features did not, and the
gain tracked that added information (Spearman 0.66). This added information can be checked with a simple
logistic model before any graph network is built.

<p align="center">
  <img src="figures/fig2_method_overview.png" width="100%" alt="Method: whole-tumour radiomic features, patient-similarity graph, two message-passing layers, and the identical network without the graph">
</p>

---

## Quick start

```bash
git clone https://github.com/hash123shaikh/Radiomics_Graph_Attention_Network_HNC.git
cd Radiomics_Graph_Attention_Network_HNC
conda env create -f environment.yml && conda activate hnc-popgraph   # 1. install
#   2. download the two TCIA collections and arrange them (see "Data" below)
python scripts/check_data.py                                         # 3. check: every line must say OK
./run_study.sh                                                       # 4. run everything
```

`run_study.sh` runs all steps in order and ends with every table (`tables/`) and figure (`figures/`).
Each step is one script, so you can also run or read them one at a time.

---

## Install

Python 3.8. The reported results were produced with the exact versions in `requirements-lock.txt`.

```bash
conda env create -f environment.yml && conda activate hnc-popgraph
# without conda:
pip install numpy==1.24.3 "setuptools>=65" && pip install -r requirements.txt
```
No GPU is needed: the networks are small and train on the CPU.

## Data

No patient data are included. Both collections are public on The Cancer Imaging Archive (TCIA);
download them with the NBIA Data Retriever.

| Cohort | Download |
|---|---|
| Head-Neck-PET-CT (development) | <https://doi.org/10.7937/K9/TCIA.2017.8oje5q00>: the DICOM collection, `INFOclinical_HN_Version2_30may2018.xlsx` (outcomes) and `INFO_GTVcontours_HN.xlsx` (GTV structure names). PET is not used. |
| HN1, MAASTRO Clinic (external test) | <https://doi.org/10.7937/tcia.2019.8kap372n>: the DICOM collection (CT and RTSTRUCT) and the clinical-data CSV |

`scripts/organize_data.py` arranges the downloads (it creates links, not copies; add `--copy` to copy):

```bash
python scripts/organize_data.py hnpet --src <download>/Head-Neck-PET-CT \
       --clinical <download>/INFOclinical_HN_Version2_30may2018.xlsx \
       --gtv-list <download>/INFO_GTVcontours_HN.xlsx --out data/Head-Neck-PET-CT
python scripts/organize_data.py hn1 --src <download>/HEAD-NECK-RADIOMICS-HN1 \
       --clinical "<download>/<HN1 clinical data>.csv" --out data/MAASTRO
```

```
data/
├── Head-Neck-PET-CT/
│   ├── Images/HN-<centre>-<nnn>/CT/*.dcm, RTSTRUCT/*.dcm
│   ├── INFOclinical_HN_Version2_30may2018.xlsx
│   ├── INFO_GTVcontours_HN.xlsx
│   └── gtv_primary_rois.csv            (created by organize_data.py)
└── MAASTRO/
    ├── Images/<HN1xxxx>/CT/*.dcm, RTSTRUCT/*.dcm
    └── clinical_data.csv
```
The data can live elsewhere: set `HNC_DATA_DIR` (or `HNC_HNPET_DIR` and `HNC_MAASTRO_DIR`). Results go to
`outputs/` unless `HNC_OUTPUT_DIR` is set.

Then check the setup:
```bash
python scripts/check_data.py
```
It checks the packages, the files, and the patient and event counts (276 / 276 / 164 development and
121 / 109 / 135 test patients for LR / DM / death). A correct setup ends with
`All checks passed: run ./run_study.sh`.

---

## Run

```bash
./run_study.sh               # all steps
N_JOBS=12 ./run_study.sh     # more parallel workers (default 4)
./run_study.sh 5             # resume from step 5, reusing steps 1-4
```

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `scripts/preprocess.py` | resamples CT and contours to 1 mm and crops them; defines the eligible patients | `outputs/preprocessed/` |
| 2 | `scripts/tumour_burden.py` | primary, nodal and total GTV volumes, number of nodal GTVs | `outputs/features/tumour_burden.csv` |
| 3 | `scripts/extract_whole_tumour_features.py` | 479 radiomic features of the whole tumour (primary + nodal GTV) | `outputs/features/whole_tumour_features.csv` |
| 4 | `scripts/cohort_summary.py` | patients and events per endpoint and cohort | `outputs/results/cohort_summary.csv` |
| 5 | `scripts/train_population_graph.py` | builds the patient graph and trains GCN, GraphSAGE, GAT and the identical no-graph MLP for every setting | `outputs/results/population_graph/` |
| 6 | `scripts/compare_graph_mlp.py` | selects the best graph and the best no-graph model on validation and compares them | `…/population_graph/*_family_selection.csv`, `*_graph_vs_mlp_*.csv` |
| 7 | `scripts/seed_robustness.py` | retrains the selected models with ten new blocks of random seeds | `…/population_graph/*_seed_robustness.csv` |
| 8 | `scripts/train_conventional_classifiers.py` | logistic regression, random forest, and tumour-volume and clinical baselines | `outputs/results/conventional/` |
| 9 | `scripts/evaluate.py` | equivalence test (±0.05 AUC), matched comparison, calibration, baselines | `outputs/results/evaluation/` |
| 10 | `scripts/graph_mechanisms.py` | why the graph adds nothing and when it could: graph statistics, graphs from clinical variables and random links, links with controlled outcome information, and two published graph methods, each against its no-graph version | `outputs/results/mechanism/` |
| 11 | `reporting/make_tables.py` | every table as CSV | `tables/` |
| 12 | `reporting/make_figures.py` | every figure as PNG and PDF | `figures/` |

**Run time.** Steps 1–3 read every DICOM series once. Step 5 dominates: about 67,000 network trainings
(18 splits × 370 configurations × 10 seeds), roughly 10 CPU-hours, so about 3 hours with `N_JOBS=4`.
Step 7 needs about 1.5 CPU-hours and step 10 about 10 CPU-hours (40 minutes with `N_JOBS=18`); the other steps take minutes.

### How the graph model works (step 5)

* **Features.** For each split, 2, 4 or 8 radiomic features are selected on the training patients
  (mRMR, lasso or a correlation filter), optionally with clinical variables (T, N, tumour volume, nodal burden).
* **Graph.** Each patient is linked to its 5, 10 or 20 most similar *training* patients (cosine
  similarity). Validation and test patients receive links but send none, so their outcomes never reach
  another patient.
* **Networks.** Two message-passing layers (GCN, GraphSAGE or GAT, 32 units) and an output layer. The
  no-graph control is the same network without the neighbour term (MLP).
* **Selection.** Of the 162 graph and 18 no-graph models per setting, the best of each on validation is
  applied once to the external test cohort. Each model averages 10 random initialisations.

---

## Outputs

**Figures** (`figures/`, drawn by `reporting/make_figures.py` from the results):

| File | Shows |
|---|---|
| `fig1_region_of_interest` | CT with the primary and nodal GTVs that form the whole-tumour region |
| `fig2_method_overview` | the graph model and its no-graph control (LaTeX source in `figures/fig2_method_overview/`) |
| `fig3_graph_vs_no_graph` | AUC difference between the graph and no-graph model, with the ±0.05 equivalence margin |
| `fig4_risk_groups` | event rates in low, intermediate and high predicted-risk groups |
| `fig5_calibration` | observed against predicted risk |
| `fig6_model_comparison` | external AUC of all models: graph, no graph, conventional ML, published CNN, baselines |
| `fig7_graph_configurations` | all 162 graph models: validation vs external AUC; graph effect by number of neighbours and GNN type |
| `fig8_when_graph_helps` | why CT links add nothing, other graph sources and published methods, and the dose-response with informative links |
| `figS1_matched_pairs` | graph minus no-graph model for all 1944 configurations with identical features |
| `figS2_seed_robustness` | external AUC after retraining with new random seeds |
| `figS3_all_configurations` | external AUC of all graph models per setting |

<p align="center">
  <img src="figures/fig3_graph_vs_no_graph.png" width="90%" alt="Difference in external AUC between graph and no-graph models, within the equivalence margin">
</p>

**Tables** (`tables/`, written by `reporting/make_tables.py`):

| File | Contents |
|---|---|
| `table1_patients.csv` | characteristics of the development and external test cohorts |
| `table2_models.csv` | the models that are compared and their role |
| `table3_graph_vs_no_graph.csv` | external AUC of the selected graph and no-graph models, with the equivalence test |
| `table4_risk_groups.csv` | events / patients per predicted-risk group, and agreement between the two models |
| `table5_external_auc.csv` | external AUC of all models next to the published CNN |
| `table6_graph_sources.csv` | graph statistics and graph-minus-no-graph AUC for every graph source and published method |

**Results of our run** are in [`results/`](results/) (aggregated, no patient data). The per-patient
predictions that some figures need are not shared, because they are derived from patient data; run the
pipeline to regenerate them.

---

## Repository layout

```
├── run_study.sh          runs every step in order
├── scripts/              one script per analysis step (see the table above)
├── hnc_popgraph/         shared code used by the scripts
│   ├── config.py         cohorts, endpoints, designs, radiomics settings, paths
│   ├── data/             DICOM and RTSTRUCT loading, contours, clinical data, splits
│   ├── features.py       feature tables, feature subsets, training-fitted preprocessing
│   ├── selection.py      mRMR and lasso feature selection
│   ├── stats.py          AUC and bootstrap confidence intervals
│   └── benchmark.py      external AUCs of the published CNN used for comparison
├── reporting/            make_tables.py and make_figures.py
├── figures/              all figures (PNG and PDF)
├── tables/               all tables (CSV)
├── results/              summary results of our run (no patient data)
├── environment.yml, requirements.txt, requirements-lock.txt
├── data/                 TCIA data (you create it; not in the repository)
└── outputs/              everything the pipeline writes (not in the repository)
```

## Reproducibility

* **No test information is used for training or model selection.** Preprocessing, feature selection
  and the clinical encoding are fitted on the training patients of each split; validation and test
  patients only receive edges from training patients.
* The splits are deterministic (seed 42) and saved in `outputs/splits/`. Networks are trained with fixed
  seeds on one CPU thread.
* With the published environment, retraining reproduces the saved predictions to within 0.00002
  (floating-point noise), and the tables and figures are regenerated identically.

## Licence

MIT (see `LICENSE`). The TCIA data are subject to the TCIA data usage policies.
