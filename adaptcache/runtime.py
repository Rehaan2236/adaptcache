"""
Online runtime: stream references, accumulate window features, predict
policy, switch when confidence >= threshold for several windows running.

Recency bookkeeping (global_last_seen) is maintained every reference,
independent of which policy is currently active — this is the free
bookkeeping a real adaptive cache controller keeps regardless of the
eviction rule in force, and is what warm() uses to hand off cache
contents in true recency order across a switch instead of discarding it
(an earlier version warmed the new cache in whatever arbitrary order the
old policy's internal structure happened to hold pages, which made every
switch artificially expensive and was part of why AdaptCache never beat
the best static policy — not the choice of ML model). A matching attempt
to also seed LFU/ARC's frequency counters from a running global count was
tried and measured worse (tested directly against an oracle, not
assumed): an ever-growing counter never decays, so it just pollutes the
cache with pages that were popular long ago and keeps feeding them back
in as "frequent" on every switch. Dropped; LFU/ARC still start warmed
pages at frequency 1, same as a cold cache would.
"""

from __future__ import annotations

from typing import Dict, List
import numpy as np

from .features import feature_vector_extended
from .policies import POLICIES, CacheBase
from .selector import predict_policy


def run_adaptcache(
    refs: List[int],
    capacity: int,
    window: int,
    clf,
    le,
    confidence_threshold: float = 0.50,
    hysteresis: int = 1,
) -> Dict:
    """hysteresis: number of consecutive windows that must agree on a new
    policy (at or above confidence_threshold) before AdaptCache actually
    switches. This damps single-window noise without needing a second
    model."""
    active_name = "LRU"
    cache: CacheBase = POLICIES[active_name](capacity)
    switches: List[dict] = []
    predictions: List[dict] = []
    pending_name = None
    pending_count = 0

    global_last_seen: Dict[int, int] = {}

    i = 0
    n = len(refs)
    while i < n:
        win = refs[i : i + window]
        if len(win) < window:
            for j, p in enumerate(win):
                global_last_seen[p] = i + j
                cache.access(p)
            break

        feats = feature_vector_extended(win, capacity=capacity)
        pred, conf = predict_policy(clf, le, feats)
        predictions.append(
            {
                "window_start": i,
                "predicted": pred,
                "confidence": conf,
                "active_before": active_name,
            }
        )

        do_switch = False
        if conf >= confidence_threshold and pred != active_name:
            if pred == pending_name:
                pending_count += 1
            else:
                pending_name = pred
                pending_count = 1
            if pending_count >= hysteresis:
                do_switch = True
        else:
            pending_name = None
            pending_count = 0

        if do_switch:
            resident = cache.pages()
            resident_sorted = sorted(resident, key=lambda p: global_last_seen.get(p, -1))
            old_hits, old_faults = cache.hits, cache.faults
            new_cache = POLICIES[pred](capacity)
            new_cache.warm(resident_sorted)
            new_cache.hits = old_hits
            new_cache.faults = old_faults
            switches.append(
                {
                    "at_ref": i,
                    "from": active_name,
                    "to": pred,
                    "confidence": conf,
                }
            )
            active_name = pred
            cache = new_cache
            pending_name = None
            pending_count = 0

        for j, p in enumerate(win):
            global_last_seen[p] = i + j
            cache.access(p)
        i += window

    return {
        "hits": cache.hits,
        "faults": cache.faults,
        "fault_rate": cache.fault_rate,
        "switches": switches,
        "n_switches": len(switches),
        "predictions": predictions,
        "final_policy": active_name,
    }
