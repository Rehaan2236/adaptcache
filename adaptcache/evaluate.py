"""Evaluation harness + plots for the Review 2 evidence/dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import pandas as pd
import matplotlib.pyplot as plt

from .policies import CLASSICAL_POLICIES, replay, replay_opt
from .runtime import run_adaptcache
from .selector import load_model

POLICY_COLORS = {
    "FIFO": "#9aa5b1",
    "LRU": "#4c6ef5",
    "LFU": "#f08c00",
    "ARC": "#12b886",
    "AdaptCache": "#e64980",
    "OPT": "#343a40",
}


def evaluate_trace(
    name: str,
    refs: List[int],
    capacity: int,
    window: int,
    model_path: Path,
) -> dict:
    clf, le, _ = load_model(model_path)
    row = {"trace": name}
    for pol in CLASSICAL_POLICIES:
        _, faults, rate = replay(pol, refs, capacity)
        row[f"{pol}_faults"] = faults
        row[f"{pol}_rate"] = rate
    _, ofaults, orate = replay_opt(refs, capacity)
    row["OPT_faults"] = ofaults
    row["OPT_rate"] = orate

    ac = run_adaptcache(refs, capacity, window, clf, le)
    row["AdaptCache_faults"] = ac["faults"]
    row["AdaptCache_rate"] = ac["fault_rate"]
    row["n_switches"] = ac["n_switches"]
    row["final_policy"] = ac["final_policy"]

    static_rates = [row[f"{p}_rate"] for p in CLASSICAL_POLICIES]
    best_static = min(static_rates)
    row["best_static_rate"] = best_static
    row["improvement"] = best_static - row["AdaptCache_rate"]
    row["beats_best_static"] = row["AdaptCache_rate"] < best_static
    row["gap_to_opt"] = row["AdaptCache_rate"] - row["OPT_rate"]
    row["_predictions"] = ac["predictions"]
    row["_switches"] = ac["switches"]
    return row


def save_summary(rows: List[dict], out_csv: Path) -> pd.DataFrame:
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    df = pd.DataFrame(clean)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def sweep_cache_sizes(
    traces: Dict[str, List[int]],
    sizes: List[int],
    model_path: Path,
    window: int,
) -> pd.DataFrame:
    """Fault rate of every policy (+ AdaptCache, + OPT) across a sweep of
    cache sizes k, per trace. The model at model_path was trained once at
    the official capacity; re-using it across k is intentional — it shows
    whether a selector trained at one cache size still transfers, which a
    live demo can probe interactively."""
    rows = []
    clf, le, _ = load_model(model_path)
    for name, refs in traces.items():
        for k in sizes:
            row = {"trace": name, "k": k}
            for pol in CLASSICAL_POLICIES:
                _, _, rate = replay(pol, refs, k)
                row[f"{pol}_rate"] = rate
            _, _, orate = replay_opt(refs, k)
            row["OPT_rate"] = orate
            ac = run_adaptcache(refs, k, window, clf, le)
            row["AdaptCache_rate"] = ac["fault_rate"]
            rows.append(row)
    return pd.DataFrame(rows)


def plot_fault_rates(df: pd.DataFrame, out_png: Path) -> None:
    traces = df["trace"].tolist()
    x = range(len(traces))
    width = 0.13
    policies = [f"{p}_rate" for p in CLASSICAL_POLICIES] + ["AdaptCache_rate", "OPT_rate"]
    labels = list(CLASSICAL_POLICIES) + ["AdaptCache", "OPT"]
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (col, lab) in enumerate(zip(policies, labels)):
        vals = df[col].tolist()
        ax.bar([xi + i * width for xi in x], vals, width, label=lab, color=POLICY_COLORS.get(lab))
    ax.set_xticks([xi + 3 * width for xi in x])
    ax.set_xticklabels(traces, rotation=25, ha="right")
    ax.set_ylabel("Fault rate")
    ax.set_title("Page fault rate — all policies, per held-out trace")
    ax.legend(ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_vs_best_static(df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    traces = df["trace"].tolist()
    x = range(len(traces))
    width = 0.35
    ax.bar([i - width / 2 for i in x], df["best_static_rate"], width, label="Best static (incl. ARC)", color="#9aa5b1")
    ax.bar([i + width / 2 for i in x], df["AdaptCache_rate"], width, label="AdaptCache", color=POLICY_COLORS["AdaptCache"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(traces, rotation=25, ha="right")
    ax.set_ylabel("Fault rate")
    ax.set_title("AdaptCache vs. best static policy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_selection_distribution(rows: List[dict], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    traces, shares = [], {p: [] for p in CLASSICAL_POLICIES}
    for r in rows:
        preds = [p["predicted"] for p in r.get("_predictions", [])]
        n = max(1, len(preds))
        traces.append(r["trace"])
        for p in CLASSICAL_POLICIES:
            shares[p].append(preds.count(p) / n)
    x = range(len(traces))
    bottom = [0.0] * len(traces)
    for p in CLASSICAL_POLICIES:
        ax.bar(x, shares[p], bottom=bottom, label=p, color=POLICY_COLORS.get(p))
        bottom = [a + b for a, b in zip(bottom, shares[p])]
    ax.set_xticks(list(x))
    ax.set_xticklabels(traces, rotation=25, ha="right")
    ax.set_ylabel("Share of windows")
    ax.set_title("Policy selection distribution (online predictions)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_model_comparison(leaderboard: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    models = leaderboard["model"].tolist()
    x = range(len(models))
    width = 0.35
    ax2 = ax.twinx()
    ax.bar([i - width / 2 for i in x], leaderboard["mean_loto_accuracy"], width, label="LOTO accuracy", color="#4c6ef5")
    ax2.bar([i + width / 2 for i in x], leaderboard["mean_fault_rate_improvement"], width, label="Δ fault rate vs best-static", color="#e64980")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_ylabel("Mean LOTO accuracy")
    ax2.set_ylabel("Mean fault-rate improvement")
    ax.set_title("Model comparison (leave-one-trace-out)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_gap_to_opt(df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    traces = df["trace"].tolist()
    x = range(len(traces))
    width = 0.3
    ax.bar([i - width for i in x], df["best_static_rate"], width, label="Best static", color="#9aa5b1")
    ax.bar(list(x), df["AdaptCache_rate"], width, label="AdaptCache", color=POLICY_COLORS["AdaptCache"])
    ax.bar([i + width for i in x], df["OPT_rate"], width, label="OPT (unreachable)", color=POLICY_COLORS["OPT"])
    ax.set_xticks(list(x))
    ax.set_xticklabels(traces, rotation=25, ha="right")
    ax.set_ylabel("Fault rate")
    ax.set_title("Gap to Belady's OPT")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def plot_cache_size_sweep(sweep_df: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    agg = sweep_df.groupby("k")[[f"{p}_rate" for p in CLASSICAL_POLICIES] + ["AdaptCache_rate", "OPT_rate"]].mean()
    for col in agg.columns:
        label = col.replace("_rate", "")
        ax.plot(agg.index, agg[col], marker="o", label=label, color=POLICY_COLORS.get(label))
    ax.set_xlabel("Cache size k")
    ax.set_ylabel("Mean fault rate across traces")
    ax.set_title("Fault rate vs. cache size")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
