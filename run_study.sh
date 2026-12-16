#!/usr/bin/env bash
# Runs the whole study, from the arranged data to every result, figure and table.
#
#   ./run_study.sh            all steps
#   ./run_study.sh 5          start at step 5 (earlier outputs are reused)
#   N_JOBS=8 ./run_study.sh   parallel workers (default 4)
#
# Before the first run: arrange the data (scripts/organize_data.py) and check it (scripts/check_data.py).
# Each step prints its progress and saves a log in outputs/logs/.
set -euo pipefail
cd "$(dirname "$0")"
FROM=${1:-1}
J=${N_JOBS:-4}
PY=${PYTHON:-python}
mkdir -p outputs/logs

step() {                       # step <number> <title> <command...>
    local n=$1 title=$2; shift 2
    if [ "$n" -lt "$FROM" ]; then return; fi
    echo "=== Step $n: $title  ($(date '+%H:%M'))"
    "$@" 2>&1 | tee "outputs/logs/step$(printf %02d "$n").log"
}

step 1  "preprocess CT and tumour contours"              $PY scripts/preprocess.py --n_jobs "$J"
step 2  "tumour burden (primary and nodal GTV volumes)"  $PY scripts/tumour_burden.py --n_jobs "$J"
step 3  "whole-tumour radiomic features"                 $PY scripts/extract_whole_tumour_features.py --n_jobs "$J"
step 4  "cohort summary"                                 $PY scripts/cohort_summary.py
step 5  "graph models (GCN, GraphSAGE, GAT) and the matched no-graph model" \
                                                         $PY scripts/train_population_graph.py --n_jobs "$J"
step 6  "select models on validation; graph vs no-graph" $PY scripts/compare_graph_mlp.py
step 7  "retrain selected models with new seeds"         $PY scripts/seed_robustness.py --n_jobs "$J"
step 8  "conventional classifiers and clinical baselines" $PY scripts/train_conventional_classifiers.py --n_jobs "$J"
step 9  "evaluation: equivalence, calibration, baselines" $PY scripts/evaluate.py
step 10 "why the graph does not help, and when it could" bash -c "
        $PY scripts/graph_mechanisms.py --n_jobs $J && $PY scripts/graph_mechanisms.py --summarise"
step 11 "tables"                                         $PY reporting/make_tables.py
step 12 "figures"                                        $PY reporting/make_figures.py
echo "=== Done. Results: outputs/results/   Tables: tables/   Figures: figures/"
