"""
AdaptCache dashboard — Streamlit frontend.

Run with:  streamlit run app.py
Expects evidence/ to exist (run `python run_pipeline.py` first); if it
doesn't, the Overview page offers to run the pipeline for you.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from adaptcache.policies import CLASSICAL_POLICIES, replay, replay_opt
from adaptcache.runtime import run_adaptcache
from adaptcache.selector import load_model

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
MODEL_PATH = EVIDENCE / "model.joblib"

POLICY_COLORS = {
    "FIFO": "#9aa5b1",
    "LRU": "#4c6ef5",
    "LFU": "#f08c00",
    "ARC": "#12b886",
    "AdaptCache": "#e64980",
    "OPT": "#343a40",
}
PHASE_COLORS = {
    "hot_loop": "#4c6ef5",
    "sequential_scan": "#9aa5b1",
    "zipf_hot": "#f08c00",
    "scan_with_hot_loop": "#12b886",
    "bursty_random": "#ae3ec9",
}

st.set_page_config(page_title="AdaptCache Dashboard", page_icon="🧠", layout="wide")


# --------------------------------------------------------------------- #
# Data loading helpers
# --------------------------------------------------------------------- #
def evidence_ready() -> bool:
    return (EVIDENCE / "00_run_log.json").exists()


@st.cache_data(show_spinner=False)
def load_json(name: str):
    path = EVIDENCE / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame:
    path = EVIDENCE / name
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def load_traces_and_manifest():
    path = EVIDENCE / "traces_and_manifest.joblib"
    if not path.exists():
        return {}, {}
    blob = joblib.load(path)
    return blob["traces"], blob["manifest"]


@st.cache_resource(show_spinner=False)
def load_selector_model():
    if not MODEL_PATH.exists():
        return None, None, None
    return load_model(MODEL_PATH)


def run_pipeline_now():
    with st.spinner("Running the full pipeline (dataset generation, model comparison, evaluation)... this takes a few minutes."):
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_pipeline.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
    st.code(result.stdout[-6000:] or "(no stdout)", language="text")
    if result.returncode != 0:
        st.error("Pipeline failed — see stderr below.")
        st.code(result.stderr[-4000:], language="text")
    else:
        st.success("Pipeline finished.")
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


# --------------------------------------------------------------------- #
# Sidebar navigation
# --------------------------------------------------------------------- #
st.sidebar.title("🧠 AdaptCache")
st.sidebar.caption("ML-driven adaptive page-replacement policy selection")
page = st.sidebar.radio(
    "Go to",
    ["Overview", "Dataset", "Model Leaderboard", "Live Simulation", "Cache-Size Sweep", "Correctness Tests"],
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Policies:** FIFO, LRU, LFU, ARC\n\n"
    "**Selector:** best of 8 ML models, chosen by measured LOTO result\n\n"
    "**Dataset:** large phase-mixed synthetic benchmark (see Dataset tab)"
)

if not evidence_ready():
    st.warning("No evidence found yet. Run the pipeline once to generate the dataset, train models, and populate every page below.")
    if st.button("▶ Run full pipeline now", type="primary"):
        run_pipeline_now()
    st.stop()

run_log = load_json("00_run_log.json") or {}


# --------------------------------------------------------------------- #
# Overview
# --------------------------------------------------------------------- #
if page == "Overview":
    st.title("AdaptCache")
    st.caption("ML-driven adaptive page-replacement policy selection — Operating Systems project")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", run_log.get("best_model", "—"))
    c2.metric("Beats best-static on", run_log.get("beats_best_static", "—"))
    c3.metric("Mean Δ vs best-static", f"{run_log.get('mean_improvement', 0):+.4f}")
    c4.metric("Mean gap to OPT", f"{run_log.get('mean_gap_to_opt', 0):.4f}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Traces", run_log.get("n_traces", "—"))
    c6.metric("Total references", f"{run_log.get('total_references', 0):,}")
    c7.metric("Window N / cache k", f"{run_log.get('window')} / {run_log.get('cache_size')}")

    st.markdown("""
### How it works
A long memory-access trace is split into fixed windows. For each window, five original
(Review 1) + five extended (Review 2) statistics are computed — reuse distance, its
tail, sequentiality, working-set size, frequency skew, reuse burstiness, longest
sequential run, distinct-page ratio, hot-set concentration, and cache pressure.
An **oracle**, during training only, replays the window under all four classical
policies and labels it with whichever faulted least. A classifier learns the
features → policy mapping; at runtime it only ever sees references already
observed, never the future, and switches the active policy when its confidence
clears a threshold for several windows in a row (damping single-window noise).

**Learned:** which classical policy fits the observed pattern.
**Not learned:** the eviction rules themselves — FIFO, LRU, LFU, ARC remain
textbook implementations, independently unit-tested (see *Correctness Tests*).
""")

    st.markdown("### Honesty note on the dataset")
    st.info(
        "The real UMass/SNIA Financial & WebSearch traces this project originally targeted are "
        "gated behind a registration + license-acceptance form, and SNIA's own repository notes "
        "they are over a decade old. Rather than fabricate having used them, this build generates "
        "a much larger, phase-structured **synthetic** benchmark modeled on documented storage/cache "
        "workload characteristics (see the Dataset tab), and says so plainly. The code still auto-loads "
        "any genuine SPC-1-format trace dropped into `data/` if you have one."
    )

    st.markdown("### Leaderboard-driven finding")
    st.write(
        "Across this benchmark, **ARC wins the large majority of non-LRU windows**, reproducing the "
        "central empirical result of the original ARC paper (Megiddo & Modha, FAST 2003): adaptively "
        "balancing recency and frequency dominates committing to either LRU or LFU alone. That's why "
        "'best static' here is computed over FIFO/LRU/LFU/ARC, not just the original three — beating "
        "that bar is a meaningfully harder, more honest target than Review 1's."
    )


# --------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------- #
elif page == "Dataset":
    st.title("Dataset")
    traces, manifest = load_traces_and_manifest()
    parse = load_json("01_trace_parse.json") or {}

    st.markdown(f"**{len(traces)} traces, {parse.get('total_references', 0):,} total references** "
                "(the original Review 1 demo set was 5 traces / 40,000 references).")

    rows = []
    for name, meta in manifest.items():
        rows.append({
            "trace": name,
            "category": meta["category"],
            "length": meta["length"],
            "unique_pages": meta["unique_pages"],
            "n_phases": meta["n_phases"],
        })
    for name in traces:
        if name not in manifest:
            rows.append({"trace": name, "category": "real (user-supplied)", "length": len(traces[name]),
                         "unique_pages": len(set(traces[name])), "n_phases": "—"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("### Phase timeline")
    st.caption("Each trace is built from many back-to-back phases, each characteristically favourable "
               "to one classical policy (or, for scan+hot-loop, specifically to ARC). This is what makes "
               "the oracle label change *within* a trace — without that, a per-window classifier has "
               "nothing to learn except which trace it's looking at.")
    trace_name = st.selectbox("Trace", sorted(manifest.keys()))
    meta = manifest[trace_name]
    phases = meta["phases"]
    fig = go.Figure()
    for ph in phases:
        fig.add_trace(go.Bar(
            x=[ph["length"]], y=["phases"], base=[ph["start"]], orientation="h",
            marker=dict(color=PHASE_COLORS.get(ph["phase_type"], "#ccc")),
            name=ph["phase_type"], showlegend=False,
            hovertext=f"{ph['phase_type']}  start={ph['start']}  len={ph['length']}",
            hoverinfo="text",
        ))
    fig.update_layout(height=160, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="reference index", yaxis_visible=False,
                       barmode="overlay", bargap=0)
    st.plotly_chart(fig, use_container_width=True)
    legend_html = "  ".join(
        f"<span style='color:{c}'>■</span> {name}" for name, c in PHASE_COLORS.items()
    )
    st.markdown(legend_html, unsafe_allow_html=True)

    st.markdown("### Raw reference pattern (first 4,000 refs)")
    refs = traces[trace_name][:4000]
    fig2 = px.scatter(x=list(range(len(refs))), y=refs, render_mode="webgl",
                       labels={"x": "reference index", "y": "page id"}, height=350)
    fig2.update_traces(marker=dict(size=3, color="#4c6ef5"))
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Phase-mix weights by category"):
        st.json({name: m["phase_mix"] for name, m in manifest.items() if name == trace_name})


# --------------------------------------------------------------------- #
# Model Leaderboard
# --------------------------------------------------------------------- #
elif page == "Model Leaderboard":
    st.title("Model Comparison")
    st.caption("Every model trained & scored under identical leave-one-trace-out conditions. "
               "Ranked by the metric that matters — resulting fault-rate improvement — not raw accuracy.")
    lb = load_csv("06_model_leaderboard.csv")
    if lb.empty:
        st.warning("No leaderboard found — run the pipeline.")
    else:
        best = lb.iloc[0]["model"]
        st.dataframe(
            lb.style.apply(lambda r: ["background-color: #12b88633" if r["model"] == best else "" for _ in r], axis=1),
            use_container_width=True, hide_index=True,
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(x=lb["model"], y=lb["mean_loto_accuracy"], name="LOTO accuracy", marker_color="#4c6ef5"))
        fig.add_trace(go.Scatter(x=lb["model"], y=lb["mean_fault_rate_improvement"], name="Δ fault rate vs best-static",
                                  mode="lines+markers", marker=dict(size=10, color="#e64980"),
                                  line=dict(color="#e64980", width=2), yaxis="y2"))
        fig.update_layout(
            height=420,
            yaxis=dict(title="LOTO accuracy"),
            yaxis2=dict(title="Δ fault rate vs best-static", overlaying="y", side="right", zeroline=True),
            legend=dict(orientation="h", y=1.15),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"### Winner: `{best}`")
        train_log = load_json("08_train_log.json") or {}
        if train_log:
            fi = train_log.get("feature_importances", {})
            if fi:
                fi_df = pd.DataFrame({"feature": list(fi.keys()), "importance": list(fi.values())}).sort_values("importance", ascending=True)
                fig3 = px.bar(fi_df, x="importance", y="feature", orientation="h", height=350)
                st.plotly_chart(fig3, use_container_width=True)
            st.caption(f"Trained on {train_log.get('n_samples')} windows, {train_log.get('n_features')} features, "
                       f"train accuracy {train_log.get('train_accuracy', 0):.3f}.")

        loto = load_csv("07_loto_scores.csv")
        if not loto.empty:
            st.markdown("### Per-trace LOTO detail (winning model)")
            st.dataframe(loto, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------- #
# Live Simulation
# --------------------------------------------------------------------- #
elif page == "Live Simulation":
    st.title("Live Simulation")
    st.caption("Pick a trace and cache configuration, run it live — not a cached screenshot.")
    traces, manifest = load_traces_and_manifest()
    clf, le, feature_names = load_selector_model()

    col1, col2, col3, col4 = st.columns(4)
    trace_name = col1.selectbox("Trace", sorted(traces.keys()))
    k = col2.slider("Cache size k", 8, 256, 64, step=8)
    window = col3.slider("Window N", 512, 8192, 4096, step=512,
                          help="The trained model was fit on 4096-reference windows (see README — "
                               "smaller windows make per-window switching lose to best-static because "
                               "the switch cost outweighs the gain). Moving this far from 4096 feeds the "
                               "classifier features it wasn't trained on.")
    threshold = col4.slider("Confidence threshold", 0.1, 0.95, 0.50, step=0.05)

    if st.button("▶ Run simulation", type="primary"):
        refs = traces[trace_name]
        with st.spinner("Replaying policies..."):
            static = {p: replay(p, refs, k) for p in CLASSICAL_POLICIES}
            _, opt_faults, opt_rate = replay_opt(refs, k)
            ac = run_adaptcache(refs, k, window, clf, le, confidence_threshold=threshold)
        best_static_rate = min(v[2] for v in static.values())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("AdaptCache fault rate", f"{ac['fault_rate']:.4f}")
        m2.metric("Best static", f"{best_static_rate:.4f}", delta=f"{best_static_rate - ac['fault_rate']:+.4f}")
        m3.metric("OPT (unreachable)", f"{opt_rate:.4f}")
        m4.metric("Switches", ac["n_switches"])

        bar_df = pd.DataFrame({
            "policy": list(CLASSICAL_POLICIES) + ["AdaptCache", "OPT"],
            "fault_rate": [static[p][2] for p in CLASSICAL_POLICIES] + [ac["fault_rate"], opt_rate],
        })
        fig = px.bar(bar_df, x="policy", y="fault_rate", color="policy",
                     color_discrete_map=POLICY_COLORS, height=380)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        # Ground-truth phase boundaries vs. AdaptCache switch points
        st.markdown("### Switch timeline vs. ground-truth phase changes")
        meta = manifest.get(trace_name)
        fig2 = go.Figure()
        if meta:
            for ph in meta["phases"]:
                fig2.add_vrect(x0=ph["start"], x1=ph["start"] + ph["length"],
                                fillcolor=PHASE_COLORS.get(ph["phase_type"], "#eee"),
                                opacity=0.18, line_width=0)
        for sw in ac["switches"]:
            fig2.add_vline(x=sw["at_ref"], line_color="#e64980", line_width=2)
        fig2.add_trace(go.Scatter(x=[p["window_start"] for p in ac["predictions"]],
                                   y=[p["confidence"] for p in ac["predictions"]],
                                   mode="lines", name="selector confidence", line=dict(color="#343a40")))
        fig2.update_layout(height=320, xaxis_title="reference index", yaxis_title="confidence",
                           margin=dict(t=10))
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Shaded bands = true generator phase (hover Dataset tab for the legend); "
                   "pink vertical lines = AdaptCache's actual switch points.")

        if ac["switches"]:
            st.markdown("### Switch log")
            st.dataframe(pd.DataFrame(ac["switches"]), use_container_width=True, hide_index=True)
        else:
            st.info("No switches this run — AdaptCache stayed on its initial policy the whole trace.")
    else:
        st.info("Configure the run above and click **Run simulation**.")


# --------------------------------------------------------------------- #
# Cache-Size Sweep
# --------------------------------------------------------------------- #
elif page == "Cache-Size Sweep":
    st.title("Fault Rate vs. Cache Size")
    sweep = load_csv("12_cache_size_sweep.csv")
    if sweep.empty:
        st.warning("No sweep data — run the pipeline.")
    else:
        trace_options = ["(mean across all traces)"] + sorted(sweep["trace"].unique().tolist())
        pick = st.selectbox("Trace", trace_options)
        cols = [f"{p}_rate" for p in CLASSICAL_POLICIES] + ["AdaptCache_rate", "OPT_rate"]
        if pick == "(mean across all traces)":
            agg = sweep.groupby("k")[cols].mean().reset_index()
        else:
            agg = sweep[sweep["trace"] == pick][["k"] + cols]
        fig = go.Figure()
        for col in cols:
            label = col.replace("_rate", "")
            fig.add_trace(go.Scatter(x=agg["k"], y=agg[col], mode="lines+markers", name=label,
                                      line=dict(color=POLICY_COLORS.get(label))))
        fig.update_layout(xaxis_title="Cache size k", yaxis_title="Fault rate", height=480)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(agg, use_container_width=True, hide_index=True)


# --------------------------------------------------------------------- #
# Correctness Tests
# --------------------------------------------------------------------- #
elif page == "Correctness Tests":
    st.title("Correctness Suite")
    st.caption("Hand-worked reference strings per policy — run live, not a static screenshot.")
    if st.button("▶ Run pytest -q", type="primary"):
        with st.spinner("Running pytest..."):
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--color=no"], cwd=str(ROOT), capture_output=True, text=True
            )
        if result.returncode == 0:
            st.success("All tests passed.")
        else:
            st.error("Some tests failed.")
        st.code((result.stdout or "") + "\n" + (result.stderr or ""), language="text")
