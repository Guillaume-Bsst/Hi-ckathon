#!/usr/bin/env bash
# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
# Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center. Licence: GNU LGPL v3 (see LICENSE).
#
# Live check (10,000 speeches) on a fresh machine, e.g. HFactory:
#   git clone https://github.com/Guillaume-Bsst/Hi-ckathon
#   bash Hi-ckathon/demo.sh [folder with the contest files]
# The trained model is not on GitHub (it is built from the confidential data). Upload it next to the repository,
# whole (final.joblib) or in parts (final.joblib.part00, part01, ...): the script finds it in the home folder.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""

echo "== 1/4 packages"
pip install -q -r requirements.txt || pip install -q $(sed 's/==.*//' requirements.txt)

echo "== 2/4 model"
mkdir -p artifacts
if [ ! -f artifacts/final.joblib ]; then
    whole=$(find -L ~ -maxdepth 4 -name final.joblib -not -path "$PWD/artifacts/*" 2>/dev/null | head -1)
    if [ -n "$whole" ]; then
        cp "$whole" artifacts/final.joblib
    else
        mapfile -t parts < <(find -L ~ -maxdepth 4 -name 'final.joblib.part*' 2>/dev/null | sort)
        [ ${#parts[@]} -gt 0 ] || { echo "Model not found: upload final.joblib or its parts to the home folder"; exit 1; }
        printf '  %s\n' "${parts[@]}"
        cat "${parts[@]}" > artifacts/final.joblib
    fi
fi
sha256sum artifacts/final.joblib | grep -q '^b457bd43' && echo "  model OK" \
    || echo "  WARNING: checksum differs from the trained model (missing or misordered part?)"

echo "== 3/4 data"
data=${1:-$(dirname "$(find -L ~ -maxdepth 5 -name sample_x_test.csv 2>/dev/null | head -1)")}
[ -f "$data/sample_x_test.csv" ] || { echo "sample_x_test.csv not found: bash demo.sh <folder>"; exit 1; }
theme=$(find -L "$data" ~ -maxdepth 5 -name dictionnaire_thematiques_parlement.xlsx 2>/dev/null | head -1)
[ -n "$theme" ] || { echo "dictionnaire_thematiques_parlement.xlsx not found"; exit 1; }
mkdir -p data
ln -sf "$(realpath "$data/sample_x_test.csv")" data/sample_x_test.csv
ln -sf "$(realpath "$theme")" data/dictionnaire_thematiques_parlement.xlsx
echo "  $data"

echo "== 4/4 predictions"
python predict.py --model artifacts/final.joblib --input data/sample_x_test.csv --n-rows 10000
