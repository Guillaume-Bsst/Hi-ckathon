# Hi!ckathon #7: AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

Team 31. Code released under the GNU LGPL v3 (see `LICENSE` and `COPYING`).
Reference repository of the event: Hi!ckathon #7 public GitHub repository (Hi! PARIS).

## Task

Predict the emotionality of parliamentary speeches (FR Senate, FR National Assembly, UK House of Commons, ...):
two regression targets, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`.

## Data

The contest data is confidential and is not versioned. Put the files in `data/`:

```
data/x_train_final.csv
data/x_test_final.csv
data/x_Italia.csv
data/y_test_zero.csv
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Live check (10,000 rows: preprocessing + inference)

```bash
python predict.py --model artifacts/final.joblib --input data/x_test_final.csv --n-rows 10000 --output predictions.csv
```

or run `demo.ipynb` top to bottom. Runs on CPU in well under a minute.

## Tests

```bash
python -m pytest
```

## Training

```bash
python train.py --targets data/y_train.csv --name final --neural
```

`train.py` cross-validates the whole stack (5 shuffled folds, the test set being a random split of the same
parliaments and periods), refits it on all training speeches, saves `artifacts/final.joblib` and writes the
leaderboard file `submissions/final.csv` in the format of `y_test_zero.csv`.

## Model

No pre-trained model is used: every weight and vocabulary is learned on the training speeches.

1. **Features** (`hickathon/features.py`): the 214 companion measures, date, parliament, and hit counts for the
   10 policy themes of the organisers' dictionary (`hickathon/themes.py`).
2. **Text stage** (`hickathon/text.py`, `hickathon/models.py`): ridge regression on word (1-2) and character (2-5)
   TF-IDF n-grams; out-of-fold predictions.
3. **Neural stage** (`hickathon/neural.py`): our own byte-level BPE tokenizer and a 4-layer transformer encoder
   trained from scratch, joined with the tabular features; out-of-fold predictions.
4. **Gradient boosting** (XGBoost) on features + the out-of-fold outputs of stages 2 and 3, one model per target.

## Analysis (societal question: comparing parliaments)

```bash
python analysis/build_corpus.py --emotion model --model artifacts/final.joblib --oof artifacts/final_oof.npy
python analysis/run_analysis.py      # writes docs/data/*.json for the web page
```

The web page is `docs/index.html` (served by GitHub Pages from `docs/`).

## Repository layout

```
hickathon/   library code (data loading, features, themes, models, metrics, analysis helpers)
train.py     cross-validation, final fit, leaderboard submission
predict.py   preprocessing + inference on new speeches
demo.ipynb   live check notebook
analysis/    corpus building and aggregation for the societal question
docs/        web page
paper/       2-page scientific paper and 1-page White Book (LaTeX)
```
