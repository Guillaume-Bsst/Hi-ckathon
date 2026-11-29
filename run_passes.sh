#!/usr/bin/env bash
# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
# Final submissions (valence 0.33, arousal 0.52 on the interim leaderboard), without any label:
#   1. teachers: latent_factor.csv (baselines.py, arousal) and valence_formulas.csv (valence_variants.py, valence);
#   2. for each target, 2 teacher <-> student passes with the light student (TF-IDF ridge + XGBoost) on ROWS
#      random training speeches (passes.py);
#   3. a last student, trained on the pass-2 teacher, predicts the test set (_student and _student_rescaled files);
#   4. blend.py: average of teacher and student, rescaled per parliament.
# About 15 min per target for 2 and 3 on a laptop GPU. NEURAL=--neural adds the transformer to the last student,
# but on 8 GB of GPU memory its test prediction ran out of memory, and 870k rows overflow the text ridge.
# Logs: artifacts/passes_logs/. Usage: bash run_passes.sh
set -euo pipefail
PY=${PYTHON:-python}
ROWS=${ROWS:-150000}
NEURAL=${NEURAL:-}
LOGS=artifacts/passes_logs
mkdir -p "$LOGS"

$PY baselines.py
$PY valence_variants.py
for target in valence arousal; do
    $PY passes.py --target "$target" --passes 2 --n-rows "$ROWS" --name "${target}_passes" \
        2>&1 | tee "$LOGS/${target}_light.log"
    $PY passes.py --target "$target" --passes 1 --first-pass 3 --n-rows "$ROWS" $NEURAL --submit-student \
        --resume "artifacts/${target}_passes_pass2_teacher.joblib" --name "${target}_passes" \
        2>&1 | tee "$LOGS/${target}_student.log"
done
$PY blend.py
