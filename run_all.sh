#!/usr/bin/env bash
# Full pipeline once the training targets are available:
#   bash run_all.sh data/y_train.csv
# 1. main model (text + neural + boosting), 2. transcription-blind ablation, 3. analysis, 4. figures and paper.
set -euo pipefail
TARGETS=${1:?usage: bash run_all.sh <targets.csv>}
PY=${PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}

$PY train.py --targets "$TARGETS" --name final --neural
$PY train.py --targets "$TARGETS" --name blind --neural --transcription-blind --no-submission
$PY analysis/build_corpus.py --emotion model --model artifacts/final.joblib --oof artifacts/final_oof.npy \
    --targets "$TARGETS" --blind-oof artifacts/blind_oof.npy
$PY analysis/robustness.py
$PY analysis/run_analysis.py
$PY analysis/explain.py --model artifacts/final.joblib
$PY analysis/make_figures.py
$PY analysis/write_results_tex.py
(cd paper && ${TECTONIC:-tectonic} -X compile paper.tex && ${TECTONIC:-tectonic} -X compile whitebook.tex)
