# Results of our run

These are copies of the summary files that `run_study.sh` writes to `outputs/results/`. They let you check
every reported number, or redraw the figures and tables, without re-running the study.

The files are aggregated (one row per model configuration or per cohort). They contain **no patient
identifiers, no per-patient predictions and no image features**; those stay in `outputs/` because they are
derived from patient data. Run the pipeline on the public TCIA data to regenerate them.

| File | Contents | Written by |
|---|---|---|
| `cohort_summary.csv` | patients, events and event rate per endpoint and cohort | `scripts/cohort_summary.py` |
| `population_graph/popgnn_burden_total_<task>_<design>.csv` | every graph and no-graph (MLP) configuration: validation AUC, external AUC, fold mean / min / max | `scripts/train_population_graph.py` |
| `population_graph/popgnn_burden_total_family_selection.csv` | configuration selected on validation for the graph and the no-graph model, with bootstrap 95% CI and the published CNN | `scripts/compare_graph_mlp.py` |
| `population_graph/popgnn_burden_total_graph_vs_mlp_paired.csv` | selected graph model vs selected no-graph model on the external test set | `scripts/compare_graph_mlp.py` |
| `population_graph/popgnn_burden_total_graph_vs_mlp_matched.csv` | graph minus no-graph AUC for configurations with identical features | `scripts/compare_graph_mlp.py` |
| `population_graph/popgnn_burden_total_seed_robustness.csv` | selected models retrained with ten new blocks of random seeds | `scripts/seed_robustness.py` |
| `conventional/classical_total_<task>_<design>.csv` | logistic regression / random forest on the same features, plus volume and clinical baselines | `scripts/train_conventional_classifiers.py` |
| `evaluation/equivalence.csv` | graph minus no-graph AUC with 95% and 90% CI and the equivalence decision (margin 0.05) | `scripts/evaluate.py` |
| `evaluation/matched_cluster.csv` | median graph minus no-graph difference over all matched pairs, patient-level bootstrap CI | `scripts/evaluate.py` |
| `evaluation/grid_distribution.csv` | external AUC over all 162 graph models per setting | `scripts/evaluate.py` |
| `evaluation/calibration.csv` | calibration intercept and slope of the selected graph model | `scripts/evaluate.py` |
| `mechanism/graph_statistics.csv` | per graph and split: homophily, neighbour-label AUC, redundancy, information added by the neighbours | `scripts/graph_mechanisms.py` |
| `mechanism/graph_variants.csv` | external AUC of every graph variant against its no-graph version, with paired bootstrap CI | `scripts/graph_mechanisms.py` |
| `evaluation/simple_baselines.csv` | logistic regression on tumour volume, on the clinical variables, and on both | `scripts/evaluate.py` |

`popgnn_burden_total` means graph models on whole-tumour features (primary + nodal GTV) with the
tumour-burden clinical variables. `MATEUS_CV` is the five-fold cross-validation and `MATEUS_COHORT` the
split by centre of the public benchmark. A configuration is written
`featureset|selector|k|g<neighbours>|model|inputs`, for example `full|lasso|8|g20|sage|imaging`.
