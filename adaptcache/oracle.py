"""
Oracle labelling: for each window, replay FIFO/LRU/LFU/ARC and label the
winner (fewest faults). Offline only — sees the full window, nothing
beyond it.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import pandas as pd

from .features import EXTENDED_FEATURE_NAMES, extract_features_extended
from .policies import CLASSICAL_POLICIES, replay
from .traces import iter_windows

TIE_PRIORITY = {"LRU": 0, "ARC": 1, "LFU": 2, "FIFO": 3}


def label_window(refs: List[int], capacity: int) -> Tuple[str, Dict[str, float]]:
    scores = {}
    for name in CLASSICAL_POLICIES:
        _, faults, _ = replay(name, refs, capacity)
        scores[name] = faults
    # fewest faults wins; ties broken by a fixed priority for stability
    winner = min(scores.keys(), key=lambda k: (scores[k], TIE_PRIORITY[k]))
    feats = extract_features_extended(refs, capacity=capacity)
    return winner, feats


def build_feature_table(
    traces: Dict[str, List[int]],
    window: int,
    capacity: int,
) -> pd.DataFrame:
    rows = []
    for tname, refs in traces.items():
        for wi, win in enumerate(iter_windows(refs, window)):
            label, feats = label_window(win, capacity)
            row = {"trace": tname, "window_id": wi, "label": label, **feats}
            for name in CLASSICAL_POLICIES:
                _, faults, rate = replay(name, win, capacity)
                row[f"faults_{name}"] = faults
                row[f"rate_{name}"] = rate
            rows.append(row)
    df = pd.DataFrame(rows)
    cols = ["trace", "window_id", "label", *EXTENDED_FEATURE_NAMES]
    extra = [c for c in df.columns if c not in cols]
    return df[cols + extra]
