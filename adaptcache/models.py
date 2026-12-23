"""
The ML model zoo. Review 1 fixed a single RandomForestClassifier; Review 2
instead trains every candidate below under identical leave-one-trace-out
conditions (see benchmark.py) and lets the measured result — not a
preference — decide which one AdaptCache actually runs with.
"""

from __future__ import annotations

from typing import Callable, Dict

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


def _scaled(estimator) -> Pipeline:
    """Distance/gradient-based models need standardised features; tree
    models don't, so only these get a scaler in front of them."""
    return Pipeline([("scaler", StandardScaler()), ("clf", estimator)])


MODEL_ZOO: Dict[str, Callable[[], object]] = {
    "DecisionTree": lambda: DecisionTreeClassifier(
        max_depth=8, min_samples_leaf=3, random_state=RANDOM_STATE
    ),
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=2, random_state=RANDOM_STATE
    ),
    "ExtraTrees": lambda: ExtraTreesClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=RANDOM_STATE
    ),
    "GradientBoosting": lambda: HistGradientBoostingClassifier(
        max_depth=6, max_iter=200, learning_rate=0.1, random_state=RANDOM_STATE
    ),
    "LogisticRegression": lambda: _scaled(
        LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
    ),
    "KNN": lambda: _scaled(KNeighborsClassifier(n_neighbors=9)),
    "SVM-RBF": lambda: _scaled(SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    "MLP": lambda: _scaled(
        MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=800, random_state=RANDOM_STATE)
    ),
}

DEFAULT_MODEL = "RandomForest"
