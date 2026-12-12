# Graph neural networks for CT-based outcome prediction in head and neck cancer: does the patient graph matter?

*A matched comparison of graph neural networks with and without the graph*

> **Target journal:** *Radiological Physics and Technology* (Springer Nature; official journal of the Japanese Society of Radiological Technology and the Japan Society of Medical Physics). Submission package ready in [`manuscript/submission/RPT/`](manuscript/submission/RPT/), December 2026.

**Contents:** [In one minute](#in-one-minute) · [The idea](#the-idea) ·
[How we tested it](#how-we-tested-it) · [What we found](#what-we-found) ·
[Why it matters](#why-it-matters-for-the-clinic) · [Quick start](#quick-start) ·
[Step by step](#step-by-step) · [Repository layout](#repository-layout) ·
[Reproducibility](#reproducibility)

---

## In one minute

After radiotherapy for head and neck cancer, some patients have their cancer come back, some develop
metastases, and some die within a few years. If we could predict this **from the planning CT scan before
treatment**, doctors could adjust treatment for each patient.

A popular new idea is to use a **graph neural network (GNN)**: put all patients in a network, connect
each patient to the patients who look most similar on CT, and let the model "learn from similar
patients". Many papers report good results with this idea, but almost none check whether the **graph
itself** is what helps.

**This project asks one simple question:**

> If we take the same model, the same patients and the same CT features, and only remove the
> connections between patients, does the prediction get worse?

**Short answer: no.** The graph model and the identical model without the graph performed the same,
gave almost the same risk to each patient, and put most patients in the same risk group.

---

## The idea

<p align="center">
  <img src="manuscript/figures/Fig2_architecture.png" width="100%" alt="How the graph model works: CT radiomic features, a patient-similarity graph, two message-passing layers, and the no-graph control">
</p>

1. **From CT to numbers.** The tumour is outlined on each patient's CT. From this region we compute
   **radiomic features**: numbers describing the tumour's size, shape, brightness and texture.
2. **From patients to a graph.** Every patient becomes a **node**. Each patient is **linked to the 5, 10
   or 20 most similar training patients** (k-nearest neighbours on the radiomic features).
3. **Learning from neighbours.** A GNN (**GCN, GraphSAGE or GAT**) mixes each patient's features with
   those of the linked patients over two layers (**message passing**) and outputs a risk between 0 and 1.
4. **The fair control.** We train the **exact same network without any links** (a multilayer perceptron,
   MLP). Same features, same layers, same training. The **only difference is the graph**, so any gap
   between the two shows what the graph adds.

---

## How we tested it

| | |
|---|---|
| **Patients** | **431** patients with head and neck cancer from **5 hospitals** in two public datasets |
| **Training** | 294 patients from four Canadian centres (TCIA *Head-Neck-PET-CT*) |
| **Testing** | 137 patients from MAASTRO Clinic, the Netherlands (TCIA *HN1*). Never used for training or model choice |
| **What we predict** | **Locoregional recurrence** and **distant metastasis** within 2 years, and **death** within 4 years |
| **Inputs** | CT radiomic features alone, or together with clinical data (T and N stage, tumour volume) |
| **Model search** | **162 graph models** per setting: 3 GNN types × 3 neighbour counts × 3 feature-selection methods (mRMR, LASSO, correlation filter) × 3 feature counts × 2 feature pools. The best on validation patients was taken to the test set |
| **Validation** | 5-fold cross-validation, and a split by hospital (two centres train, two validate), following the protocol of a published CNN (Mateus et al., *Sci Rep* 2023) |
| **Main test** | Is the graph model **equivalent** to the no-graph model? Paired bootstrap, equivalence margin ±0.05 AUC (TOST) |
| **Clinical checks** | Do both models give each patient the **same risk**? Do they put patients in the **same low / intermediate / high risk group**? Are the risks **calibrated**? |

---

## What we found

<p align="center">
  <img src="manuscript/figures/fig_forest.png" width="90%" alt="Forest plot: difference in external AUC between the graph and no-graph models, all within or near the ±0.05 equivalence band">
</p>

| Question | Answer |
|---|---|
| Does the graph improve prediction? | **No.** Graph and no-graph models were **equivalent in 14 of 18** comparisons (differences −0.02 to +0.05 AUC). Over **1944 matched pairs**, the graph won only **35%** of the time |
| Do they give patients the same risk? | **Yes.** Correlation between their predicted risks was **0.96–0.97** |
| Do they put patients in the same risk group? | **Mostly.** **81–88%** of test patients landed in the same low, intermediate or high risk group |
| Do the risk groups mean anything clinically? | **Yes.** Death within 4 years: **64%** in the high-risk group against **25%** in the low-risk group. Distant metastasis: **29%** against **3%** |
| Are the predicted risks reliable as numbers? | **Not yet.** Both models were **poorly calibrated** and would need local recalibration before use |
| How do they compare with simpler options? | Similar to the published **CNN**, and **tumour volume alone** in a logistic regression did about as well for distant metastasis and survival |

<p align="center">
  <img src="manuscript/figures/fig_riskgroups.png" width="90%" alt="Event rates in low, intermediate and high risk groups for the graph and no-graph models">
</p>

---

## Why it matters for the clinic

* A graph model must **store the training patients** and rebuild the graph for every new patient. If
  it gives the same answer as a model without the graph, the simpler model is easier to deploy, check
  and explain.
* Studies that propose graph models should **always report the same network without the graph**.
  Without that control, any gain may come from the features or the tuning, not from the graph.
* What drove performance here was **what the features describe** (tumour volume, clinical stage), not
  the connections between patients.

The full paper is in [`manuscript/main.pdf`](manuscript/main.pdf) and the supplement is in
[`manuscript/supplementary.pdf`](manuscript/supplementary.pdf). Results of our run are in
[`results/`](results/).

---

## Quick start

```bash
git clone https://github.com/hash123shaikh/Radiomics_Graph_Attention_Network_HNC.git
cd Radiomics_Graph_Attention_Network_HNC
conda env create -f environment.yml && conda activate hnc-popgraph   # 1. install
#   2. download the two TCIA collections and arrange them  (see "Step by step", 2)
python scripts/check_data.py                                         # 3. check: all lines must say OK
./run_study.sh                                                       # 4. run everything
```

**The starting point is `run_study.sh`.** It runs every analysis step in order and finishes with the
tables, figures and numbers of the manuscript. Each step is a separate script in `scripts/`, so you can
also run or inspect them one at a time.

---

## Step by step

### 1. Install
Python 3.8 is required; the published results were produced with the exact package versions in
`requirements-lock.txt`.

```bash
conda env create -f environment.yml && conda activate hnc-popgraph
# without conda:
pip install numpy==1.24.3 "setuptools>=65" && pip install -r requirements.txt
```
A GPU is not needed: the networks are small and are trained on the CPU.

### 2. Download and arrange the data
No patient data are included in this repository. Both collections are public on The Cancer Imaging
Archive (TCIA). Download the images with the NBIA Data Retriever.

| Cohort | Download from TCIA |
|---|---|
| Head-Neck-PET-CT | <https://doi.org/10.7937/K9/TCIA.2017.8oje5q00>: the DICOM collection, `INFOclinical_HN_Version2_30may2018.xlsx` (outcomes) and `INFO_GTVcontours_HN.xlsx` (names of the GTV structures). PET is not used. |
| HN1 (MAASTRO) | <https://doi.org/10.7937/tcia.2019.8kap372n>: the DICOM collection (CT and RTSTRUCT) and the clinical-data CSV |

Then let `scripts/organize_data.py` build the folder layout. It creates links, not copies (add
`--copy` to copy), and never modifies the downloads.

```bash
python scripts/organize_data.py hnpet --src <download>/Head-Neck-PET-CT \
       --clinical <download>/INFOclinical_HN_Version2_30may2018.xlsx \
       --gtv-list <download>/INFO_GTVcontours_HN.xlsx --out data/Head-Neck-PET-CT
python scripts/organize_data.py hn1 --src <download>/HEAD-NECK-RADIOMICS-HN1 \
       --clinical "<download>/<HN1 clinical data>.csv" --out data/MAASTRO
```

Result:
```
data/
├── Head-Neck-PET-CT/
│   ├── Images/HN-<centre>-<nnn>/CT/*.dcm, RTSTRUCT/*.dcm   CT of the PET/CT and the GTV structure set
│   ├── INFOclinical_HN_Version2_30may2018.xlsx             clinical data and outcomes
│   ├── INFO_GTVcontours_HN.xlsx                            primary and nodal GTV structure names
│   └── gtv_primary_rois.csv                                primary-GTV structure(s) per patient (created)
└── MAASTRO/
    ├── Images/<HN1xxxx>/CT/*.dcm, RTSTRUCT/*.dcm
    └── clinical_data.csv
```
The data can live elsewhere: set `HNC_DATA_DIR` (or `HNC_HNPET_DIR` and `HNC_MAASTRO_DIR`). Results go
to `outputs/` unless `HNC_OUTPUT_DIR` is set.

### 3. Check
```bash
python scripts/check_data.py
```
This checks the packages, the files and the patient and event counts against the paper. A correct
setup ends with:
```
Patients with outcome data (events), compared with the paper
  [OK] HNPET    LR: 276 patients (30 events); paper 276 (30)
  [OK] HNPET    DM: 276 patients (27 events); paper 276 (27)
  [OK] HNPET    OS: 164 patients (44 events); paper 164 (44)
  [OK] MAASTRO  LR: 121 patients (30 events); paper 121 (30)
  [OK] MAASTRO  DM: 109 patients (7 events); paper 109 (7)
  [OK] MAASTRO  OS: 135 patients (45 events); paper 135 (45)

All checks passed: run ./run_study.sh
```

### 4. Run
```bash
./run_study.sh               # all steps
N_JOBS=12 ./run_study.sh     # more parallel workers (default 4)
./run_study.sh 6             # resume from step 6, reusing the outputs of steps 1-5
```
Each step prints its progress, and a copy is kept in `outputs/logs/stepNN.log`.

| Step | Script | What it does | Main output (in `outputs/`) |
|---|---|---|---|
| 1 | `preprocess.py` | resamples CT and primary GTV to 1 mm and crops them | `preprocessed/<patient>_preprocessed.npz` |
| 2 | `extract_primary_gtv_features.py` | 1223 radiomic features of the primary GTV | `features/primary_gtv_features.csv` |
| 3 | `tumour_burden.py` | primary, nodal and total GTV volumes, number of nodal GTVs | `features/tumour_burden.csv` |
| 4 | `extract_whole_tumour_features.py` | 479 radiomic features of the whole tumour (primary + nodal GTVs) | `features/whole_tumour_features.csv` |
| 5 | `cohort_summary.py` | patients and events per endpoint and cohort | `results/cohort_summary.csv` |
| 6 | `train_population_graph.py --region total --clinical burden` | **main analysis**: the full grid of graph networks and MLPs, for 3 endpoints × 2 designs; creates the splits | `splits/*.json`, `results/population_graph/popgnn_burden_total_*` |
| 7 | `train_population_graph.py` (3 more runs) | the other three representations of the 2×2 ablation | `results/population_graph/popgnn_total_*`, `popgnn_burden_*`, `popgnn_*` |
| 8 | `compare_graph_mlp.py` | best graph vs best MLP vs the CNN; paired bootstrap; matched comparison | `results/population_graph/*_family_selection.csv`, `*_graph_vs_mlp_paired.csv`, `*_graph_vs_mlp_matched.csv` |
| 9 | `seed_robustness.py` | retrains every chosen model with 10 new 10-seed ensembles | `results/population_graph/popgnn_burden_total_seed_robustness.csv` |
| 10 | `train_conventional_classifiers.py` | logistic regression and random forests on the same features and splits | `results/conventional/classical_total_*` |
| 11 | `manuscript/scripts/make_assets.py` | all tables, figures and quoted numbers of the manuscript | `manuscript/generated/` |
| 12 | `train_conventional_classifiers.py --region primary`, `revision_checks.py`, `manuscript/scripts/make_revision_tables.py`, `manuscript/scripts/make_clinical_figures.py` | revision analyses: risk groups and calibration plots of graph vs no-graph, equivalence of graph and no-graph networks (±0.05 AUC), patient-level bootstrap of the matched comparison, external AUC over the whole grid, region contrast with identical features, volume-only baseline, calibration | `results/revision/*.csv`, `manuscript/tables/numbers_revision.tex`, `numbers_clinical.tex`, Tables 3, 4, S8 and S9, Figs. 3, 4 and 6 |

**Run time.** Steps 1–4 read every DICOM series once, so their duration depends mainly on disk speed.
Steps 6 and 7 dominate the total. One network training takes 0.2–1.1 s on one CPU core, and one
representation needs about 67,000 trainings (18 splits × 370 configurations × 10 seeds). That is
roughly 10 CPU-hours per representation: about 3 hours with `N_JOBS=4`, or under an hour with
`N_JOBS=18` or more (there are 18 splits to run in parallel). Steps 6 and 7 together are four
representations. Step 9 needs about 1.5 CPU-hours; steps 5, 8 and 11 take minutes.

---

## What to expect

**During step 6** the script reports, for every endpoint, design and input set, the configuration
chosen on validation and its external result. For distant metastasis:
```
DM MATEUS_CV     imaging          chosen orig+shape|ucorr|4|g5|mlp|imaging             val 0.78 test 0.88 fold-mean 0.85
DM MATEUS_CV     imaging+clinical chosen orig+shape|ucorr|4|g5|mlp|imaging+clinical    val 0.80 test 0.87 fold-mean 0.86
DM MATEUS_COHORT imaging          chosen full|lasso|8|g20|sage|imaging                 val 0.90 test 0.87 fold-mean 0.87
DM MATEUS_COHORT imaging+clinical chosen full|lasso|8|g20|gcn|imaging+clinical         val 0.89 test 0.85 fold-mean 0.85
```
**Step 8** prints the central comparison. The table gives the external AUC of the model chosen on
validation among all models (`all`), graph networks only (`graph`) and MLPs only (`mlp`), next to the
published CNN (`mateus`). CV rows are means of the five per-fold AUCs:
```
family                                 all  graph    mlp  mateus
task design        inputs
DM   MATEUS_COHORT imaging           0.870  0.870  0.861    0.89
     MATEUS_CV     imaging           0.850  0.848  0.850    0.83
LR   MATEUS_COHORT imaging           0.627  0.627  0.636    0.45
OS   MATEUS_CV     imaging           0.734  0.734  0.742    0.63
...
graph  beats Mateus in 9/12
mlp    beats Mateus in 8/12
```
It then lists the paired bootstrap of the chosen graph network against the chosen MLP on MAASTRO
(difference in AUC, 95% interval and p value) for all 18 endpoint × design × input combinations.

**At the end** `manuscript/generated/` holds every table (`tables/*.tex`), every figure
(`figures/*.pdf`, `*.png`) and `tables/numbers.tex`, the file that supplies every number quoted in the
manuscript text. With the published environment these files are identical to those in the repository.

---

## Reading the results

The summary tables from our own run are included in [`results/`](results/) (no patient-level data), so every number in the manuscript can be checked without re-running the study.

Each grid run writes two files per endpoint and design to `outputs/results/population_graph/`:

* `<prefix>_<task>_<design>.csv`: one row per configuration, with `val_auc` (used for choosing),
  `test_auc` (MAASTRO, pooled over folds), `test_auc_fold_mean`, `_fold_min` and `_fold_max`;
* `<prefix>_pred_<task>_<design>.csv.gz`: the validation and test probabilities of every
  configuration and patient.

A configuration is written as `featureset|selector|k|g<neighbours>|model|inputs`. For example,
`full|lasso|8|g20|sage|imaging` means all features, LASSO selection, 8 features, 20 training neighbours
per node, GraphSAGE, imaging only. The prefix names the representation:

| Prefix | Radiomic region | Clinical variables |
|---|---|---|
| `popgnn_burden_total` | whole tumour | tumour burden (main analysis) |
| `popgnn_total` | whole tumour | volume bins (as in the CNN study) |
| `popgnn_burden` | primary GTV | tumour burden |
| `popgnn` | primary GTV | volume bins |

Where the results appear in the manuscript:

| Manuscript | Source |
|---|---|
| Table 1 (patients) | `results/cohort_summary.csv`, `features/tumour_burden.csv`, clinical data |
| Table 3, Fig. 3 (graph vs no-graph, equivalence) | `results/revision/equivalence.csv`, `results/revision/matched_cluster.csv`, `popgnn_burden_total_graph_vs_mlp_paired.csv` |
| Table 4, Fig. 4 (risk groups, calibration) | `results/revision/risk_groups.csv`, `results/revision/calibration.csv` |
| Table 5, Fig. 5 (comparison with the CNN and simple models) | `popgnn_burden_total_family_selection.csv`, `results/conventional/`, `results/revision/simple_baselines.csv` |
| Fig. 6 (all 162 graph models) | `results/revision/grid_distribution.csv` |
| Figs. S1–S2 (matched pairs, seeds) | `popgnn_burden_total_graph_vs_mlp_matched.csv`, `popgnn_burden_total_seed_robustness.csv` |
| Table S9, Fig. S3 (primary GTV vs whole tumour) | the four `*_family_selection.csv` files, `results/revision/region_paired.csv` |

---

## Repository layout

```
├── run_study.sh                  START HERE: runs steps 1-11 in order
├── scripts/
│   ├── organize_data.py          arrange the TCIA downloads into data/
│   ├── check_data.py             check packages, files and patient counts
│   ├── preprocess.py             step 1
│   ├── extract_primary_gtv_features.py        step 2
│   ├── tumour_burden.py          step 3
│   ├── extract_whole_tumour_features.py       step 4
│   ├── cohort_summary.py         step 5
│   ├── train_population_graph.py              steps 6-7 (graph networks and MLP)
│   ├── compare_graph_mlp.py      step 8
│   ├── seed_robustness.py        step 9
│   └── train_conventional_classifiers.py      step 10
├── hnc_popgraph/                 shared code used by the scripts
│   ├── config.py                 cohorts, endpoints, designs, radiomics settings, paths
│   ├── data/
│   │   ├── loader.py             DICOM CT and RTSTRUCT loading, contour rasterisation
│   │   ├── clinical.py           outcome labels and clinical variables
│   │   ├── delineations.py       primary and nodal GTV structures, whole-tumour mask
│   │   ├── preprocessing.py      1 mm resampling and cropping
│   │   └── splits.py             eligible patients and the study splits
│   ├── features.py               feature tables, feature subsets, node-feature preprocessing
│   ├── selection.py              mRMR and LASSO
│   ├── stats.py                  AUC and bootstrap confidence intervals
│   └── benchmark.py              published CNN results (Mateus et al. 2023)
├── manuscript/                   the paper: main.tex, supplementary.tex, title page, cover letter,
│   │                             figures, tables
│   ├── scripts/                  make_assets.py (step 11), make_revision_tables.py and
│   │                             make_clinical_figures.py (step 12), make_checklists.py, make_report.py
│   └── generated/                raw output of make_assets.py
├── results/                      summary tables from our run (aggregated, no patient data);
│                                 revision/ holds the revision analyses
├── archive/                      files of the earlier AJSE submission (AJSE-S-26-20070)
├── environment.yml, requirements.txt, requirements-lock.txt
├── data/                         TCIA data (you create it; not in the repository)
└── outputs/                      everything the pipeline produces (not in the repository)
```

---

## Reproducibility

* **No information from the test cohort is used for training or model choice.** Feature
  preprocessing, feature selection and the clinical encoder are fitted on the training patients of
  each split. Validation and test patients only receive edges from training patients, so their labels
  cannot reach other nodes.
* The splits are deterministic (seed 42) and saved in `outputs/splits/`. Every network is trained with
  fixed seeds on one CPU thread.
* With the published environment, retraining the reported models from the extracted features
  reproduces the saved predictions to within 0.00002 (floating-point noise), the conventional
  classifiers reproduce exactly, and every manuscript table and number is regenerated identically.
* Reporting follows TRIPOD+AI, CLAIM 2024 and CLEAR; the completed checklists, with METRICS and RQS
  scores, are in the supplementary information (`manuscript/supplementary.pdf`).

## Licence
MIT (see `LICENSE`). The TCIA data are subject to the TCIA data usage policies.
