"""
Trace parsing / page mapping + the AdaptCache synthetic benchmark generator.

Real UMass/SNIA SPC-1 files (ASU,LBA,size,opcode,timestamp) are supported
if dropped into data/*.spc — load_trace_pages() parses that exact format.
The SNIA IOTTA / UMass Trace Repository itself gates the original
Financial1/2 and WebSearch1-3 captures behind a license + registration
form and documents them as "over 10 years old, not representative of
modern workloads" — so this project does not attempt to smuggle them in.
Instead, generate_benchmark_traces() below builds a large, phase-structured
synthetic benchmark that is explicit about being synthetic. See
DATASET.md (written by run_pipeline.py) for full methodology, trace sizes
and per-phase breakdown.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import numpy as np


PAGE_SIZE = 4096  # bytes -> page id = LBA // (PAGE_SIZE/512); we treat LBA as block


def lba_to_page(lba: int, size: int = PAGE_SIZE, page_bytes: int = PAGE_SIZE) -> int:
    """Map logical block address to a fixed-size page id."""
    return int(lba) // max(1, page_bytes // 512) if page_bytes else int(lba)


def parse_spc1_line(line: str) -> Optional[tuple]:
    """
    SPC-1 / UMass CSV-ish: ASU,LBA,size,opcode,timestamp
    Returns (asu, lba, size, opcode, ts) or None.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    parts = [p.strip() for p in line.replace(" ", ",").split(",") if p.strip() != ""]
    if len(parts) < 5:
        parts = line.split()
    if len(parts) < 5:
        return None
    try:
        asu = int(float(parts[0]))
        lba = int(float(parts[1]))
        size = int(float(parts[2]))
        opcode = parts[3]
        ts = float(parts[4])
        return asu, lba, size, opcode, ts
    except ValueError:
        return None


def load_trace_pages(path: Path, max_refs: Optional[int] = None) -> List[int]:
    pages: List[int] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = parse_spc1_line(line)
            if rec is None:
                continue
            _, lba, size, _, _ = rec
            start = lba_to_page(lba)
            n_pages = max(1, (size + PAGE_SIZE - 1) // PAGE_SIZE)
            for off in range(n_pages):
                pages.append(start + off)
                if max_refs and len(pages) >= max_refs:
                    return pages
    return pages


def iter_windows(refs: List[int], window: int) -> Iterator[List[int]]:
    for i in range(0, len(refs) - window + 1, window):
        yield refs[i : i + window]


# =====================================================================
# Phase generators — each produces a List[int] of page references that
# is characteristically favourable to one classical policy (or, for
# scan_with_hot_loop, specifically to ARC over plain LRU/FIFO). Mixing
# many phases of many lengths inside one trace is what makes the oracle
# label change *within* a trace, which is the only way a per-window
# classifier has anything non-trivial to learn (a trace that is one
# pattern end-to-end only ever produces one label and the "classifier"
# degenerates into memorising which trace it is).
# =====================================================================

def _phase_hot_loop(rng: np.random.Generator, n: int, cursor: int) -> List[int]:
    """Strong temporal locality: a small hot set, revisited constantly,
    with occasional cold excursions. Favours LRU."""
    hot_size = int(rng.integers(12, 48))
    hot = list(range(cursor, cursor + hot_size))
    cold_lo, cold_hi = cursor + hot_size, cursor + hot_size + 300
    refs = []
    for _ in range(n):
        if rng.random() < 0.80:
            refs.append(int(rng.choice(hot)))
        else:
            refs.append(int(rng.integers(cold_lo, cold_hi)))
    return refs


def _phase_sequential_scan(rng: np.random.Generator, n: int, cursor: int) -> List[int]:
    """Long one-pass scan, essentially no reuse. Compulsory misses only
    for every classical policy — but flushes whatever a recency-only
    policy was holding, which is what scan_with_hot_loop exploits."""
    return list(range(cursor, cursor + n))


def _phase_zipf_hot(rng: np.random.Generator, n: int, cursor: int) -> List[int]:
    """Zipf-distributed references over a moderate page range: a
    concentrated hot core plus a long thin tail. Favours LFU, which
    tracks cumulative frequency rather than recency."""
    n_pages = int(rng.integers(150, 600))
    alpha = float(rng.uniform(1.1, 1.6))
    pages = np.arange(1, n_pages + 1)
    weights = 1.0 / np.power(pages, alpha)
    weights /= weights.sum()
    draws = rng.choice(pages, size=n, p=weights)
    return (cursor + draws).astype(int).tolist()


def _phase_scan_with_hot_loop(rng: np.random.Generator, n: int, cursor: int) -> List[int]:
    """Interleaves short sequential scans with a small hot loop — the
    textbook ARC showcase: a one-off scan floods a plain LRU/FIFO cache
    and evicts the hot loop, while ARC's ghost lists learn to protect
    the loop after the first flood."""
    hot_size = int(rng.integers(10, 30))
    hot = list(range(cursor, cursor + hot_size))
    scan_cursor = cursor + hot_size + 500
    refs: List[int] = []
    produced = 0
    while produced < n:
        loop_reps = int(rng.integers(6, 20))
        for _ in range(loop_reps):
            refs.extend(hot)
        produced += loop_reps * hot_size
        scan_len = int(rng.integers(80, 260))
        refs.extend(range(scan_cursor, scan_cursor + scan_len))
        scan_cursor += scan_len
        produced += scan_len
    return refs[:n]


def _phase_bursty_random(rng: np.random.Generator, n: int, cursor: int) -> List[int]:
    """Near-uniform random access over a wide span: no exploitable
    locality, a noise/control phase that no classical policy can do
    much with (keeps the dataset honest — not every window is a clean
    win for somebody)."""
    span = int(rng.integers(500, 2000))
    return (cursor + rng.integers(0, span, size=n)).astype(int).tolist()


PHASE_GENERATORS = {
    "hot_loop": _phase_hot_loop,
    "sequential_scan": _phase_sequential_scan,
    "zipf_hot": _phase_zipf_hot,
    "scan_with_hot_loop": _phase_scan_with_hot_loop,
    "bursty_random": _phase_bursty_random,
}

# Category -> phase-type mixing weights. Categories echo real storage/
# cache benchmarking folklore (search-engine index lookups, OLTP ledger
# updates, mail-store fan-out, media/sequential streaming, scientific
# sweep codes) without claiming to *be* any specific captured trace.
CATEGORY_MIX = {
    "WebSearch": {"hot_loop": 0.35, "zipf_hot": 0.35, "scan_with_hot_loop": 0.15, "bursty_random": 0.15},
    "Financial": {"hot_loop": 0.25, "scan_with_hot_loop": 0.35, "zipf_hot": 0.20, "bursty_random": 0.20},
    "Mail": {"zipf_hot": 0.50, "hot_loop": 0.20, "bursty_random": 0.30},
    "Media": {"sequential_scan": 0.55, "scan_with_hot_loop": 0.30, "hot_loop": 0.15},
    "OLTP": {"scan_with_hot_loop": 0.40, "hot_loop": 0.30, "zipf_hot": 0.20, "bursty_random": 0.10},
    "Scientific": {"sequential_scan": 0.45, "zipf_hot": 0.25, "hot_loop": 0.20, "bursty_random": 0.10},
    "Mixed": {"hot_loop": 0.2, "zipf_hot": 0.2, "scan_with_hot_loop": 0.2, "sequential_scan": 0.2, "bursty_random": 0.2},
}

# (name, category, target_length, seed)
# Lengths set ~4x the first draft (which was already ~22x Review 1's
# 40,000-reference demo set) so that even at the coarser 4096-reference
# operating window (see README.md item 4) there are still enough
# windows-per-trace for leave-one-trace-out training to have real signal.
TRACE_SPECS: List[Tuple[str, str, int, int]] = [
    ("WebSearch_1", "WebSearch", 240_000, 101),
    ("WebSearch_2", "WebSearch", 240_000, 102),
    ("WebSearch_3", "WebSearch", 240_000, 103),
    ("Financial_1", "Financial", 280_000, 201),
    ("Financial_2", "Financial", 280_000, 202),
    ("Mail_1", "Mail", 180_000, 301),
    ("Mail_2", "Mail", 180_000, 302),
    ("Media_1", "Media", 200_000, 401),
    ("Media_2", "Media", 200_000, 402),
    ("OLTP_1", "OLTP", 260_000, 501),
    ("OLTP_2", "OLTP", 260_000, 502),
    ("Scientific_1", "Scientific", 220_000, 601),
    ("Scientific_2", "Scientific", 220_000, 602),
    ("Mixed_1", "Mixed", 240_000, 701),
    ("Mixed_2", "Mixed", 240_000, 702),
]


def _write_spc1(path: Path, pages: List[int]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("# ASU,LBA,size,opcode,timestamp\n")
        for i, p in enumerate(pages):
            lba = p * (PAGE_SIZE // 512)
            f.write(f"0,{lba},{PAGE_SIZE},r,{i}\n")


def generate_benchmark_traces(
    out_dir: Path,
    specs: Optional[List[Tuple[str, str, int, int]]] = None,
    phase_len_range: Tuple[int, int] = (800, 3000),
) -> Tuple[Dict[str, List[int]], Dict[str, dict]]:
    """Build the AdaptCache synthetic benchmark: many long, phase-mixed
    traces across several workload categories. Returns (traces, manifest)
    where manifest[name] carries category, length, and the ordered phase
    log (type/start/length) used for ground-truth-vs-selector comparison
    in the dashboard.
    """
    specs = specs or TRACE_SPECS
    out_dir.mkdir(parents=True, exist_ok=True)
    traces: Dict[str, List[int]] = {}
    manifest: Dict[str, dict] = {}

    for name, category, target_len, seed in specs:
        rng = np.random.default_rng(seed)
        weights = CATEGORY_MIX[category]
        phase_names = list(weights.keys())
        phase_probs = np.array(list(weights.values()))
        phase_probs = phase_probs / phase_probs.sum()

        refs: List[int] = []
        phase_log: List[dict] = []
        cursor = 0
        while len(refs) < target_len:
            ptype = rng.choice(phase_names, p=phase_probs)
            plen = int(rng.integers(*phase_len_range))
            plen = min(plen, target_len - len(refs) + 50)
            gen = PHASE_GENERATORS[ptype]
            phase_refs = gen(rng, plen, cursor)
            phase_log.append(
                {"phase_type": str(ptype), "start": len(refs), "length": len(phase_refs)}
            )
            refs.extend(phase_refs)
            cursor += int(rng.integers(600, 2500))  # keep page ids drifting forward

        refs = refs[:target_len]
        traces[name] = refs
        manifest[name] = {
            "category": category,
            "length": len(refs),
            "unique_pages": len(set(refs)),
            "n_phases": len(phase_log),
            "phase_mix": weights,
            "phases": phase_log,
        }
        _write_spc1(out_dir / f"{name}.spc", refs)

    return traces, manifest


def generate_synthetic_traces(out_dir: Path, seed: int = 42) -> Dict[str, List[int]]:
    """Back-compat shim: Review 1's 5-trace, 8k-ref demo set. Superseded by
    generate_benchmark_traces() but kept so old scripts/tests still work."""
    traces, _ = generate_benchmark_traces(
        out_dir,
        specs=[
            ("WebSearch_1", "WebSearch", 8_000, seed + 1),
            ("WebSearch_2", "Media", 8_000, seed + 2),
            ("WebSearch_3", "Mail", 8_000, seed + 3),
            ("Financial_1", "Financial", 8_000, seed + 4),
            ("Financial_2", "Financial", 8_000, seed + 5),
        ],
    )
    return traces


def load_real_traces(data_dir: Path) -> Dict[str, List[int]]:
    """Pick up any genuine SPC-1-format trace files a user drops into
    data/ (e.g. a real UMass/SNIA capture obtained under their license).
    Recognised automatically alongside the synthetic benchmark."""
    out: Dict[str, List[int]] = {}
    if not data_dir.exists():
        return out
    known = {spec[0] for spec in TRACE_SPECS}
    for path in sorted(data_dir.glob("*.spc")):
        name = path.stem
        if name in known:
            continue  # these are the generated benchmark files, not externally supplied
        pages = load_trace_pages(path)
        if pages:
            out[f"Real_{name}"] = pages
    return out
