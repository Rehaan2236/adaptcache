"""
Model comparison. Every candidate in MODEL_ZOO is trained and scored under
identical leave-one-trace-out conditions, on two kinds of metric:

  - raw classification quality (accuracy, macro-F1, mean confidence)
  - the metric that actually matters: when that model drives AdaptCache,
    does the resulting online fault rate beat the best static policy on
    the held-out trace, and by how much.

The leaderboard is sorted by the second metric first — a classifier that
scores 99% accuracy but never improves the fault rate is worse, for this
project's purpose, than one that scores 85% and reliably wins.
"""

from __future__ import annotations

from typing import Dict, List
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .models import MODEL_ZOO
from .policies import CLASSICAL_POLICIES, replay
from .runtime import run_adaptcache
from .selector import FEATURE_NAMES, train_model


def compare_models(
    df: pd.DataFrame,
    traces: Dict[str, List[int]],
    capacity: int,
    window: int,
    verbose: bool = True,
) -> pd.DataFrame:
    rows = []
    trace_names = sorted(df["trace"].unique())

    for model_name in MODEL_ZOO:
        accs, f1s, confs, improvements, switch_counts = [], [], [], [], []
        for held in trace_names:
            if held not in traces:
                continue
            train_df = df[df["trace"] != held]
            test_df = df[df["trace"] == held]
            if train_df.empty or test_df.empty:
                continue

            clf, le, _ = train_model(train_df, model_name=model_name)
            Xte = test_df[FEATURE_NAMES].to_numpy()
            yte = le.transform(test_df["label"].to_numpy())
            pred = clf.predict(Xte)
            proba = clf.predict_proba(Xte)
            accs.append(accuracy_score(yte, pred))
            f1s.append(f1_score(yte, pred, average="macro", zero_division=0))
            confs.append(float(proba.max(axis=1).mean()))

            refs = traces[held]
            static_rates = [replay(p, refs, capacity)[2] for p in CLASSICAL_POLICIES]
            best_static = min(static_rates)
            ac = run_adaptcache(refs, capacity, window, clf, le)
            improvements.append(best_static - ac["fault_rate"])
            switch_counts.append(ac["n_switches"])

        if not accs:
            continue
        row = {
            "model": model_name,
            "mean_loto_accuracy": sum(accs) / len(accs),
            "mean_macro_f1": sum(f1s) / len(f1s),
            "mean_confidence": sum(confs) / len(confs),
            "mean_fault_rate_improvement": sum(improvements) / len(improvements),
            "traces_beaten": sum(1 for v in improvements if v > 1e-9),
            "n_traces": len(improvements),
            "mean_switches_per_trace": sum(switch_counts) / len(switch_counts),
        }
        rows.append(row)
        if verbose:
            print(
                f"[benchmark] {model_name:<18} acc={row['mean_loto_accuracy']:.3f} "
                f"f1={row['mean_macro_f1']:.3f} "
                f"dFault={row['mean_fault_rate_improvement']:+.4f} "
                f"beats={row['traces_beaten']}/{row['n_traces']}"
            )

    out = pd.DataFrame(rows).sort_values(
        ["mean_fault_rate_improvement", "mean_loto_accuracy"], ascending=False
    ).reset_index(drop=True)
    return out


def pick_best_model(leaderboard: pd.DataFrame) -> str:
    if leaderboard.empty:
        from .models import DEFAULT_MODEL

        return DEFAULT_MODEL
    return str(leaderboard.iloc[0]["model"])
