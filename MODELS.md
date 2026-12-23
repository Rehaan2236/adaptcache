# AdaptCache — Model Comparison

Review 1 fixed a single `RandomForestClassifier`. Review 2 instead trains
every candidate below under identical leave-one-trace-out conditions
(`adaptcache/benchmark.py:compare_models`) and lets the measured result —
not a preference — pick the one `run_pipeline.py` actually wires into
AdaptCache.

## Candidates (`adaptcache/models.py`)

| Model | Family | Notes |
|---|---|---|
| DecisionTree | tree | the interpretable floor — splits read as rules |
| RandomForest | tree ensemble | Review 1's choice; variance reduction, little tuning |
| ExtraTrees | tree ensemble | more randomised splits than RF, often lower variance |
| GradientBoosting | boosted trees (`HistGradientBoostingClassifier`) | usually the accuracy ceiling among cheap tabular models |
| LogisticRegression | linear | scaled features; a sanity-check linear baseline |
| KNN | instance-based | scaled features; no training cost, prediction-time lookup |
| SVM-RBF | kernel | scaled features; `probability=True` so it can still gate confidence |
| MLP | neural net | small (32, 16) hidden layers; scaled features |

Tree-based models train directly on raw features; distance/gradient-based
ones (LogisticRegression, KNN, SVM-RBF, MLP) go through a `StandardScaler`
first (`adaptcache/models.py:_scaled`).

## How the leaderboard is scored

Two kinds of metric, in this priority order:

1. **Mean fault-rate improvement vs. best-static**, per held-out trace —
   the metric that actually matters. A classifier scoring 99% raw
   accuracy but never improving the fault rate is worse, for this
   project's purpose, than one scoring 85% that reliably wins.
2. **Mean LOTO accuracy / macro-F1** — tie-breaker, and reported
   separately so a near-invisible minority class (LFU — see DATASET.md)
   doesn't hide behind a headline accuracy number that a macro-averaged
   score would catch.

Both are computed the same way: train on 14 traces, test (and run the
full online simulation) on the 15th, repeated once per held-out trace,
never mixing windows from the held-out trace into training.

## Where the result lives

- `evidence/06_model_leaderboard.csv` — the full comparison table
- `evidence/07_loto_scores.csv` — per-trace detail for the winning model
- `evidence/08_train_log.json` — winning model's hyperparameters, train
  accuracy, feature importances
- Dashboard **Model Leaderboard** tab — the same data, interactively,
  plus the feature-importance chart for whichever model won this run

## Why the switching mechanism mattered more than the model choice

Before comparing models at all, a perfect (non-learned) oracle — replay
all four policies on each window, always pick the true winner — was
tested against the original per-window switching mechanism. It *still*
lost to best-static, because every switch rebuilt the cache from scratch,
discarding recency/frequency history. That ruled out "try a better
classifier" as the fix on its own: no model, however accurate, can
outperform an oracle using the same costly switching mechanism. Fixing
the mechanism (continuous recency bookkeeping feeding `warm()`) and the
operating window (see README) came first; the model comparison in this
file is what happens on top of a mechanism that can actually win.
