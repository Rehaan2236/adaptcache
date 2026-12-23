"""
Window feature extraction.

Review 1 fixed five (kept, unchanged):
1. mean reuse distance
2. 90th-percentile reuse distance
3. sequentiality ratio
4. working-set size
5. frequency skew (Gini)

Review 2 extension — five more statistics added to separate workloads that
the original five alias together (e.g. a scan-with-hot-loop and a pure
scan both read as "low sequentiality, large working set" under the
original five; the extension below tells them apart so the classifier
has a real decision boundary to learn instead of memorising which trace
it is):
6. reuse-distance coefficient of variation (bursty reuse vs. steady reuse)
7. longest sequential run, normalised by window length
8. distinct-page ratio (working_set / N)
9. hot-20 share (fraction of refs touching the busiest 20% of distinct pages)
10. cache-pressure ratio (working_set / cache capacity) — needs capacity
"""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

FEATURE_NAMES = [
    "mean_reuse",
    "p90_reuse",
    "sequentiality",
    "working_set",
    "gini_skew",
]

EXTENDED_FEATURE_NAMES = FEATURE_NAMES + [
    "reuse_cv",
    "max_run_ratio",
    "distinct_ratio",
    "hot20_share",
    "cache_pressure",
]


def _reuse_distances(refs: List[int]) -> List[float]:
    last: Dict[int, int] = {}
    dists: List[float] = []
    for i, p in enumerate(refs):
        if p in last:
            dists.append(float(i - last[p]))
        last[p] = i
    return dists


def _gini(counts: np.ndarray) -> float:
    if counts.size == 0 or counts.sum() == 0:
        return 0.0
    x = np.sort(counts.astype(float))
    n = x.size
    idx = np.arange(1, n + 1)
    return float((2 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1) / n)


def _longest_run(refs: List[int]) -> int:
    best = cur = 1 if refs else 0
    for a, b in zip(refs, refs[1:]):
        if b == a + 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def extract_features(refs: List[int]) -> Dict[str, float]:
    """The original Review 1 five-feature vector."""
    if not refs:
        return {k: 0.0 for k in FEATURE_NAMES}

    dists = _reuse_distances(refs)
    if dists:
        mean_reuse = float(np.mean(dists))
        p90_reuse = float(np.percentile(dists, 90))
    else:
        mean_reuse = float(len(refs))
        p90_reuse = float(len(refs))

    seq = 0
    for a, b in zip(refs, refs[1:]):
        if b == a + 1:
            seq += 1
    sequentiality = seq / max(1, len(refs) - 1)

    working_set = float(len(set(refs)))

    _, counts = np.unique(refs, return_counts=True)
    gini_skew = _gini(counts)

    return {
        "mean_reuse": mean_reuse,
        "p90_reuse": p90_reuse,
        "sequentiality": sequentiality,
        "working_set": working_set,
        "gini_skew": gini_skew,
    }


def extract_features_extended(refs: List[int], capacity: Optional[int] = None) -> Dict[str, float]:
    """Review 1 five + Review 2 five. Backward compatible: callers that
    only know FEATURE_NAMES can still index into this dict."""
    base = extract_features(refs)
    if not refs:
        return {**base, **{k: 0.0 for k in EXTENDED_FEATURE_NAMES[len(FEATURE_NAMES):]}}

    dists = _reuse_distances(refs)
    if dists:
        mean_d = float(np.mean(dists))
        std_d = float(np.std(dists))
        reuse_cv = std_d / mean_d if mean_d > 0 else 0.0
    else:
        reuse_cv = 0.0

    max_run_ratio = _longest_run(refs) / max(1, len(refs))
    distinct_ratio = base["working_set"] / max(1, len(refs))

    pages, counts = np.unique(refs, return_counts=True)
    order = np.argsort(-counts)
    n_hot = max(1, int(0.2 * len(pages)))
    hot_pages = set(pages[order[:n_hot]].tolist())
    hot20_share = sum(1 for p in refs if p in hot_pages) / max(1, len(refs))

    cache_pressure = (base["working_set"] / capacity) if capacity else 0.0

    return {
        **base,
        "reuse_cv": reuse_cv,
        "max_run_ratio": float(max_run_ratio),
        "distinct_ratio": float(distinct_ratio),
        "hot20_share": float(hot20_share),
        "cache_pressure": float(cache_pressure),
    }


def feature_vector(refs: List[int]) -> np.ndarray:
    f = extract_features(refs)
    return np.array([f[k] for k in FEATURE_NAMES], dtype=float)


def feature_vector_extended(refs: List[int], capacity: Optional[int] = None) -> np.ndarray:
    f = extract_features_extended(refs, capacity)
    return np.array([f[k] for k in EXTENDED_FEATURE_NAMES], dtype=float)
