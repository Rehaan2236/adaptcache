"""
AdaptCache end-to-end pipeline — Review 2 rebuild.

ML models (compared, best one wins): DecisionTree, RandomForest,
  ExtraTrees, GradientBoosting, LogisticRegression, KNN, SVM-RBF, MLP
Policies: FIFO, LRU, LFU, ARC (+ Belady's OPT as the unreachable bound)
Language: Python

Usage:
  pip install -r requirements.txt
  python run_pipeline.py
  pytest -q
  streamlit run app.py        # interactive dashboard
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

# sklearn's `delayed`-without-`Parallel` UserWarning fires on every single
# n_jobs=-1 fit (RandomForest/ExtraTrees), which across ~15 LOTO folds x
# multiple model-comparison passes produces millions of near-identical
# lines and visibly slows the run down with console/log I/O. Harmless.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

import pandas as pd

from adaptcache.traces import generate_benchmark_traces, load_real_traces
from adaptcache.oracle import build_feature_table
from adaptcache.benchmark import compare_models, pick_best_model
from adaptcache.selector import (
    FEATURE_NAMES,
    leave_one_trace_out,
    save_model,
    train_model,
)
from adaptcache.evaluate import (
    evaluate_trace,
    plot_cache_size_sweep,
    plot_fault_rates,
    plot_gap_to_opt,
    plot_model_comparison,
    plot_selection_distribution,
    plot_vs_best_static,
    save_summary,
    sweep_cache_sizes,
)
from adaptcache.policies import CLASSICAL_POLICIES, replay
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVIDENCE = ROOT / "evidence"
MODEL_PATH = EVIDENCE / "model.joblib"

# Cache size k=64 kept from Review 1. Window N moved from the original
# 256 to 4096 — see README.md item 4: at N=256 even a *perfect* oracle
# making per-window switches loses to best-static, because the switch
# cost (rebuilding cache state) outweighs the gain at that granularity.
# Measured directly before touching the model; not an arbitrary choice.
WINDOW = 4096
CACHE_SIZE = 64
SWEEP_SIZES = [16, 32, 64, 128, 256]


def main() -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("=" * 72)
    print("AdaptCache pipeline — Review 2")
    print(f"Candidate policies: {', '.join(CLASSICAL_POLICIES)}  (+ OPT bound)")
    print(f"window N={WINDOW}  cache k={CACHE_SIZE}")
    print("=" * 72)

    # --- Module: Trace Parser & Page Mapping (+ dataset generation) ---
    print("\n[1] Generating the AdaptCache synthetic benchmark...")
    traces, manifest = generate_benchmark_traces(DATA)
    real_traces = load_real_traces(DATA)
    if real_traces:
        print(f"  found {len(real_traces)} real trace file(s) in data/ — included alongside the benchmark")
        traces.update(real_traces)
    total_refs = sum(len(v) for v in traces.values())
    print(f"  {len(traces)} traces, {total_refs:,} total references")
    for name, refs in traces.items():
        cat = manifest.get(name, {}).get("category", "real")
        print(f"  {name:15s} [{cat:10s}] {len(refs):>7,} refs  unique={len(set(refs)):>6,}")

    parse_report = {
        "n_traces": len(traces),
        "total_references": total_refs,
        "page_mapping": "page_id = LBA // (PAGE_SIZE/512)",
        "refs_per_trace": {k: len(v) for k, v in traces.items()},
        "dataset": "AdaptCache synthetic benchmark v2 (phase-mixed) — see DATASET.md",
    }
    (EVIDENCE / "01_trace_parse.json").write_text(json.dumps(parse_report, indent=2), encoding="utf-8")
    (EVIDENCE / "01b_phase_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    joblib.dump({"traces": traces, "manifest": manifest}, EVIDENCE / "traces_and_manifest.joblib")
    print("  -> evidence/01_trace_parse.json, evidence/01b_phase_manifest.json, evidence/traces_and_manifest.joblib")

    # --- Module: Cache Simulator sample ---
    print("\n[2] Cache simulation sample (WebSearch_1)...")
    sample = traces["WebSearch_1"]
    sim_lines = []
    for pol in CLASSICAL_POLICIES:
        hits, faults, rate = replay(pol, sample, CACHE_SIZE)
        line = f"{pol}: hits={hits} faults={faults} fault_rate={rate:.4f}"
        sim_lines.append(line)
        print(" ", line)
    (EVIDENCE / "02_cache_sim.txt").write_text("\n".join(sim_lines), encoding="utf-8")

    # --- Modules: Feature extraction + Oracle labelling + Feature table ---
    print("\n[3] Oracle labelling (FIFO/LRU/LFU/ARC) + feature table...")
    df = build_feature_table(traces, window=WINDOW, capacity=CACHE_SIZE)
    df.to_parquet(EVIDENCE / "features_labelled.parquet", index=False)
    df.to_csv(EVIDENCE / "features_labelled.csv", index=False)
    balance = df["label"].value_counts().to_dict()
    print(f"  windows={len(df)}  class_balance={balance}")
    (EVIDENCE / "03_feature_sample.txt").write_text(df.head(12).to_string(index=False), encoding="utf-8")
    (EVIDENCE / "04_oracle_labels.txt").write_text(
        df[["trace", "window_id", "label"] + [f"faults_{p}" for p in CLASSICAL_POLICIES]].head(20).to_string(index=False),
        encoding="utf-8",
    )
    (EVIDENCE / "05_class_balance.json").write_text(json.dumps({str(k): int(v) for k, v in balance.items()}, indent=2), encoding="utf-8")

    # --- Module: Model comparison (the "try multiple ML models" step) ---
    print("\n[4] Comparing the model zoo under leave-one-trace-out CV...")
    print("    (scored primarily on resulting fault-rate improvement, not raw accuracy)")
    leaderboard = compare_models(df, traces, CACHE_SIZE, WINDOW)
    leaderboard.to_csv(EVIDENCE / "06_model_leaderboard.csv", index=False)
    best_model = pick_best_model(leaderboard)
    print(f"\n  BEST MODEL: {best_model}")
    print(leaderboard.to_string(index=False))

    # --- Module: ML Selector (best model) + LOTO CV ---
    print(f"\n[5] Leave-one-trace-out CV detail for {best_model}...")
    loto = leave_one_trace_out(df, model_name=best_model, verbose=False)
    loto.to_csv(EVIDENCE / "07_loto_scores.csv", index=False)
    print(loto.to_string(index=False))
    print(f"  mean selector accuracy={loto['selector_accuracy'].mean():.3f}  mean majority baseline={loto['majority_baseline'].mean():.3f}")

    clf, le, info = train_model(df, model_name=best_model)
    save_model(clf, le, MODEL_PATH, model_name=best_model, feature_names=FEATURE_NAMES)
    (EVIDENCE / "08_train_log.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  saved {MODEL_PATH}")
    print(f"  feature importances: {info['feature_importances']}")

    # --- Module: Runtime switching + Evaluation (held-out, online) ---
    print(f"\n[6] Online AdaptCache evaluation per trace (model={best_model})...")
    rows = []
    for name, refs in traces.items():
        train_df = df[df["trace"] != name]
        if train_df.empty:
            train_df = df
        clf_i, le_i, _ = train_model(train_df, model_name=best_model)
        tmp = EVIDENCE / f"_tmp_{name}.joblib"
        save_model(clf_i, le_i, tmp, model_name=best_model, feature_names=FEATURE_NAMES)
        row = evaluate_trace(name, refs, CACHE_SIZE, WINDOW, tmp)
        rows.append(row)
        print(
            f"  {name:15s} AdaptCache={row['AdaptCache_rate']:.4f} "
            f"best_static={row['best_static_rate']:.4f} "
            f"OPT={row['OPT_rate']:.4f} "
            f"Delta={row['improvement']:+.4f} switches={row['n_switches']} "
            f"beats_static={row['beats_best_static']}"
        )
        pd.DataFrame(row["_predictions"]).to_csv(EVIDENCE / f"09_predictions_{name}.csv", index=False)
        pd.DataFrame(row["_switches"]).to_csv(EVIDENCE / f"10_switches_{name}.csv", index=False)

    summary = save_summary(rows, EVIDENCE / "11_evaluation_summary.csv")
    n_beat = int(summary["beats_best_static"].sum())
    print(f"\n[7] Summary — AdaptCache beats best-static on {n_beat}/{len(summary)} held-out traces")
    cols = ["trace"] + [f"{p}_rate" for p in CLASSICAL_POLICIES] + [
        "AdaptCache_rate", "OPT_rate", "best_static_rate", "improvement", "n_switches", "beats_best_static"
    ]
    print(summary[cols].to_string(index=False))

    # --- Cache-size sweep ---
    print(f"\n[8] Cache-size sweep k={SWEEP_SIZES} (model={best_model})...")
    sweep = sweep_cache_sizes(traces, SWEEP_SIZES, MODEL_PATH, WINDOW)
    sweep.to_csv(EVIDENCE / "12_cache_size_sweep.csv", index=False)

    # --- Charts ---
    print("\n[9] Writing charts...")
    plot_fault_rates(summary, EVIDENCE / "13_fault_rates.png")
    plot_vs_best_static(summary, EVIDENCE / "14_vs_best_static.png")
    plot_selection_distribution(rows, EVIDENCE / "15_selection_distribution.png")
    plot_model_comparison(leaderboard, EVIDENCE / "16_model_comparison.png")
    plot_gap_to_opt(summary, EVIDENCE / "17_gap_to_opt.png")
    plot_cache_size_sweep(sweep, EVIDENCE / "18_cache_size_sweep.png")
    for f in ("13_fault_rates.png", "14_vs_best_static.png", "15_selection_distribution.png",
              "16_model_comparison.png", "17_gap_to_opt.png", "18_cache_size_sweep.png"):
        print(f"  -> evidence/{f}")

    # --- Final run log, used by the dashboard ---
    run_log = {
        "best_model": best_model,
        "n_traces": len(traces),
        "total_references": total_refs,
        "window": WINDOW,
        "cache_size": CACHE_SIZE,
        "beats_best_static": f"{n_beat}/{len(summary)}",
        "mean_improvement": float(summary["improvement"].mean()),
        "mean_gap_to_opt": float(summary["gap_to_opt"].mean()),
        "runtime_seconds": round(time.time() - t_start, 1),
    }
    (EVIDENCE / "00_run_log.json").write_text(json.dumps(run_log, indent=2), encoding="utf-8")

    for name in traces:
        tmp = EVIDENCE / f"_tmp_{name}.joblib"
        if tmp.exists():
            tmp.unlink()

    print("\nDONE in {:.1f}s.".format(time.time() - t_start))
    print(f"Best model: {best_model} | beats best-static on {n_beat}/{len(summary)} traces")
    print("Evidence written to evidence/. Launch the dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
