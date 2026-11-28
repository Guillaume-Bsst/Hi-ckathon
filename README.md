# Hi!ckathon #7: AI & Democracy

> The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and
> Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center.

Team 31. Code released under the GNU LGPL v3 (see `LICENSE` and `COPYING`).
Reference repository of the event: Hi! PARIS Hi!ckathon public GitHub repository, https://github.com/hi-paris/Hickathon

## Task

Predict the emotionality of parliamentary speeches (FR Senate, FR National Assembly, UK House of Commons, US
Congress): two scores, `valence_chunks_weighted_mean` and `arousal_chunks_weighted_mean`. **The contest gives no
training labels**, so the measure is built without any (weak supervision, see below).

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
python baselines.py                          # lexicon-only submissions, no training
python train.py --weak --neural --name final # full model, about 45 min on one GPU
bash run_all.sh                              # everything: model, ablation, analysis, figures, paper
```

`train.py --weak` trains the student with 5 shuffled folds (out-of-fold predictions), fits the combination rule,
refits on all training speeches, saves `artifacts/final.joblib` and writes the leaderboard files
`submissions/final.csv` (combined), `final_teacher.csv` and `final_student.csv` in the format of `y_test_zero.csv`.
With a label file, `--targets data/y_train.csv` trains the same stack on the labels instead.

## Model

No pre-trained model and no label are used: every weight and vocabulary is learned on the training speeches.

1. **Teacher** (`hickathon/weak.py`): mean NRC valence and arousal of the speech's lexicon words (given by the
   organisers, computed on an English version), with half of the valence of negated words reversed.
2. **Student**, trained from scratch on the teacher's scores without seeing any lexicon feature:
   - features (`hickathon/features.py`): the non-lexical companion measures, date, parliament, and hit counts for the
     10 policy themes of the organisers' dictionary (`hickathon/themes.py`);
   - text stage (`hickathon/text.py`, `hickathon/models.py`): ridge regression on word (1-2) and character (2-5)
     TF-IDF n-grams of the source-language text; out-of-fold predictions;
   - neural stage (`hickathon/neural.py`): our own byte-level BPE tokenizer and a 4-layer transformer encoder,
     joined with the tabular features; out-of-fold predictions;
   - gradient boosting (XGBoost) on the features + the out-of-fold outputs of the two text stages.
3. **Combination** (`hickathon/weak.py`): `student + n / (n + k) * (teacher - student)`, where `n` is the number of
   lexicon words of the speech and `k` is estimated from how the teacher-student gap shrinks with `n`
   (empirical Bayes).

## Analysis (societal question: comparing parliaments)

```bash
python analysis/build_corpus.py --emotion model --model artifacts/final.joblib --oof artifacts/final_combined_oof.npy
python analysis/run_analysis.py      # writes docs/data/*.json for the web page
```

The web page is `docs/index.html` (served by GitHub Pages from `docs/`).

## Repository layout

```
hickathon/   library code (data loading, features, themes, models, metrics, analysis helpers)
train.py     cross-validation, final fit, leaderboard submission
baselines.py lexicon-only submissions (no training)
predict.py   preprocessing + inference on new speeches
demo.ipynb   live check notebook
analysis/    corpus building and aggregation for the societal question
docs/        web page
paper/       2-page scientific paper and 1-page White Book (LaTeX)
```
