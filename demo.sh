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
MODEL_SHA=b457bd43239be3f391b529021fe46beb5530b23288bef603d51edeb2646345d8
declare -A PART_SHA=(
    [part00]=b96ee459b841068ec1a7130d27b5b09e83a6158745e80f57b7bbea764baced46
    [part01]=074ae7433b0923aa99286488869473f798e5db6f0636b4fedddf2e46f952ef1f
    [part02]=b20ceddb559c321999580e88a3fc14ac9bcba905992f81932f627b40362ca38e
    [part03]=280a387019694db42dcfe6e65720480c9ce73a65699dc04f6cbdd9542587180b
)
sha() { sha256sum "$1" | cut -c1-64; }
mkdir -p artifacts
if [ ! -f artifacts/final.joblib ] || [ "$(sha artifacts/final.joblib)" != "$MODEL_SHA" ]; then
    rm -f artifacts/final.joblib
    declare -A found=()
    # Parts are recognised by their checksum, whatever their name or folder after the upload.
    while IFS= read -r f; do
        s=$(sha "$f")
        [ "$s" = "$MODEL_SHA" ] && { cp "$f" artifacts/final.joblib; break; }
        match=""
        for p in "${!PART_SHA[@]}"; do [ "${PART_SHA[$p]}" = "$s" ] && match=$p && found[$p]=$f; done
        [ -n "$match" ] || echo "  damaged or unknown, ignored: $f ($(stat -c %s "$f") bytes)"
    done < <(find -L ~ -maxdepth 4 -type f \( -name '*part0*' -o -name 'final*.joblib' \) -not -path "$PWD/artifacts/*" 2>/dev/null)
    if [ ! -f artifacts/final.joblib ]; then
        ok=1
        for p in part00 part01 part02 part03; do
            if [ -n "${found[$p]:-}" ]; then echo "  $p OK: ${found[$p]}"; else echo "  $p MISSING or damaged: upload it again"; ok=0; fi
        done
        [ $ok = 1 ] || exit 1
        cat "${found[part00]}" "${found[part01]}" "${found[part02]}" "${found[part03]}" > artifacts/final.joblib
    fi
fi
[ "$(sha artifacts/final.joblib)" = "$MODEL_SHA" ] || { rm -f artifacts/final.joblib; echo "  model damaged"; exit 1; }
echo "  model OK"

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
