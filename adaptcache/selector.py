"""
ML Selector — generic over the MODEL_ZOO (models.py). benchmark.py picks
the winner; run_pipeline.py wires that choice in as MODEL_NAME before the
online evaluation runs. Leave-one-trace-out cross-validation throughout,
as fixed at Review 1: split by trace, never by window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from .features import EXTENDED_FEATURE_NAMES
from .models import DEFAULT_MODEL, MODEL_ZOO
from .policies import CLASSICAL_POLICIES

FEATURE_NAMES = EXTENDED_FEATURE_NAMES
MODEL_NAME = DEFAULT_MODEL  # overwritten by run_pipeline.py once benchmark.compare_models() picks a winner


class FixedLabelEncoder:
    """Classes fixed in advance to the four classical policies, instead of
    whatever sklearn's LabelEncoder happens to see in one split. LFU wins
    only a handful of windows in this benchmark (ARC subsumes it almost
    everywhere — see DATASET.md); a per-fold LabelEncoder fit only on the
    training split would raise "unseen label" the moment a held-out trace
    carries the only LFU example. This never can, since every class is
    always in the codomain regardless of what the split actually contains."""

    classes_ = np.array(CLASSICAL_POLICIES)
    _index = {name: i for i, name in enumerate(CLASSICAL_POLICIES)}

    def fit(self, y=None):
        return self

    def fit_transform(self, y):
        return self.transform(y)

    def transform(self, y):
        return np.array([self._index[v] for v in y])

    def inverse_transform(self, y):
        return np.array([self.classes_[int(i)] for i in y])


def _feature_importances(clf, feature_names: list) -> dict:
    est = clf
    if hasattr(est, "named_steps"):
        est = est.named_steps.get("clf", est)
    if hasattr(est, "feature_importances_"):
        return {feature_names[i]: float(v) for i, v in enumerate(est.feature_importances_)}
    if hasattr(est, "coef_"):
        coefs = np.abs(est.coef_).mean(axis=0)
        total = float(coefs.sum()) or 1.0
        return {feature_names[i]: float(v / total) for i, v in enumerate(coefs)}
    return {}


def train_model(
    df: pd.DataFrame,
    model_name: Optional[str] = None,
    feature_names: Optional[list] = None,
) -> Tuple[object, FixedLabelEncoder, dict]:
    model_name = model_name or MODEL_NAME
    feature_names = feature_names or FEATURE_NAMES
    X = df[feature_names].to_numpy()
    le = FixedLabelEncoder()
    y = le.fit_transform(df["label"].to_numpy())
    clf = MODEL_ZOO[model_name]()
    clf.fit(X, y)
    train_acc = accuracy_score(y, clf.predict(X))
    info = {
        "model": model_name,
        "train_accuracy": float(train_acc),
        "classes": list(le.classes_),
        "n_samples": int(len(df)),
        "n_features": len(feature_names),
        "feature_importances": _feature_importances(clf, feature_names),
    }
    return clf, le, info


def leave_one_trace_out(
    df: pd.DataFrame,
    model_name: Optional[str] = None,
    feature_names: Optional[list] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Train on all traces except one; test on held-out trace."""
    model_name = model_name or MODEL_NAME
    feature_names = feature_names or FEATURE_NAMES
    records = []
    traces = sorted(df["trace"].unique())
    for held in traces:
        train = df[df["trace"] != held]
        test = df[df["trace"] == held]
        if train.empty or test.empty:
            continue
        clf, le, _ = train_model(train, model_name, feature_names)
        Xte = test[feature_names].to_numpy()
        yte = le.transform(test["label"].to_numpy())
        pred = clf.predict(Xte)
        proba = clf.predict_proba(Xte)
        acc = accuracy_score(yte, pred)
        majority = test["label"].value_counts().idxmax()
        maj_acc = float((test["label"] == majority).mean())
        records.append(
            {
                "held_out_trace": held,
                "n_test": len(test),
                "selector_accuracy": float(acc),
                "majority_baseline": maj_acc,
                "beats_majority": acc > maj_acc,
                "mean_confidence": float(proba.max(axis=1).mean()),
            }
        )
        if verbose:
            print(f"\n[LOTO] held-out={held}  acc={acc:.3f}  majority={maj_acc:.3f}")
            labels = list(range(len(le.classes_)))
            print(
                classification_report(
                    yte, pred, labels=labels, target_names=list(le.classes_), zero_division=0
                )
            )
    return pd.DataFrame(records)


def save_model(clf, le, path: Path, model_name: Optional[str] = None, feature_names: Optional[list] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "label_encoder": le,
            "features": feature_names or FEATURE_NAMES,
            "name": model_name or MODEL_NAME,
        },
        path,
    )


def load_model(path: Path):
    blob = joblib.load(path)
    return blob["model"], blob["label_encoder"], blob["features"]


def predict_policy(clf, le, features: np.ndarray) -> Tuple[str, float]:
    X = features.reshape(1, -1)
    pred = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]
    label = le.inverse_transform([pred])[0]
    conf = float(proba.max())
    return label, conf


def predict_distribution(clf, le, features: np.ndarray) -> Tuple[str, float, dict]:
    """Like predict_policy, but also returns the full per-class probability
    distribution (keyed by policy name) so the runtime can compare the
    predicted policy's confidence against the CURRENTLY ACTIVE policy's own
    probability, not just an absolute threshold -- see runtime.py's
    switch_margin: a classifier's top-1 call can clear an absolute
    confidence bar while barely edging out the status quo, which is exactly
    the kind of marginal call a switch (with its real state-transfer cost)
    shouldn't be spent on."""
    X = features.reshape(1, -1)
    proba = clf.predict_proba(X)[0]
    pred_idx = int(np.argmax(proba))
    pred_class = clf.classes_[pred_idx]
    label = le.inverse_transform([pred_class])[0]
    conf = float(proba[pred_idx])
    prob_by_label = {
        le.inverse_transform([cls])[0]: float(p) for cls, p in zip(clf.classes_, proba)
    }
    return label, conf, prob_by_label
