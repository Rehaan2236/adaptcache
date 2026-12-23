# AdaptCache — Dataset

## Why this isn't the literal UMass/SNIA trace files

Review 1 named the dataset as "UMass Trace Repository — WebSearch 1-3,
Financial 1-2 (SPC-1 format)". Those captures are real, and are the ones
used in the original ARC paper (Megiddo & Modha, *ARC: A Self-Tuning, Low
Overhead Replacement Cache*, FAST 2003). They are hosted by the SNIA IOTTA
repository, but downloading them requires submitting a name, affiliation
and email through a license-acceptance form — and SNIA's own FAQ notes the
traces are "over 10 years old" and cautions against treating them as
representative of modern workloads. Rather than script around a personal-data
form or quietly rename a fabricated file to `Financial_1.spc` and call it
the real thing, this project is explicit: **the benchmark below is
synthetic**, built to be large and to exercise exactly the pattern
categories that storage/cache-replacement literature discusses (search-index
lookups, OLTP ledgers, mail-store fan-out, media streaming, scientific
sweeps). `adaptcache/traces.py:load_real_traces()` will automatically pick
up a genuine SPC-1-format file if you drop one into `data/` — nothing has
to change in the pipeline to use real data the moment it's available.

## What's actually generated

`adaptcache/traces.py:generate_benchmark_traces()` builds **15 traces,
~3,480,000 references total** (the Review 1 demo set was 5 traces /
40,000 references — a ~87x increase):

| Trace | Category | Length |
|---|---|---|
| WebSearch_1/2/3 | search-index lookups | 240,000 each |
| Financial_1/2 | OLTP ledger | 280,000 each |
| Mail_1/2 | mail-store fan-out | 180,000 each |
| Media_1/2 | sequential streaming | 200,000 each |
| OLTP_1/2 | transaction processing | 260,000 each |
| Scientific_1/2 | sweep/scan codes | 220,000 each |
| Mixed_1/2 | even blend of all phase types | 240,000 each |

(An earlier draft used 1/4 these lengths — ~870,000 refs total. It was
large enough to fix the generalisation problem, see below, but at the
4096-reference operating window that only gave ~14 training windows per
trace. Scaled up 4x so leave-one-trace-out has real signal per fold:
~56 windows/trace, ~840 total.)

Each trace is **not** one pattern end to end — it's 25-38 back-to-back
*phases*, each drawn from a category-specific weighted mix of five
generators:

- **hot_loop** — small hot set (12-48 pages), 80% locality → favours LRU
- **sequential_scan** — a long one-pass scan, no reuse → compulsory misses
  for every policy (this is what tie-breaking exists for)
- **zipf_hot** — Zipf-distributed draws over 150-600 pages, α∈[1.1,1.6]
  → the classical LFU-friendly shape
- **scan_with_hot_loop** — short scans interleaved with a small hot loop,
  repeated several times → the textbook ARC showcase (resists the scan
  flushing the loop, which plain LRU/FIFO cannot)
- **bursty_random** — near-uniform noise over a wide span → a control
  phase where no policy has a real edge

This is what fixes the core problem in the original build: with one
pattern per trace, a per-window oracle label is nearly constant within a
trace, so leave-one-trace-out cross-validation degenerates into "guess
which trace this is" and the classifier never generalises (confirmed:
the old 5-trace set produced LOTO accuracy numerically identical to the
majority-class baseline on 4/5 folds, and AdaptCache never switched a
single time across any trace). With phases mixed inside every trace, the
oracle label genuinely changes within a trace, and the five original +
five extended window features below actually separate the phases instead
of just fingerprinting which trace produced them.

## Features (10 total)

**Original (Review 1 fixed):** mean reuse distance, 90th-percentile reuse
distance, sequentiality ratio, working-set size, frequency skew (Gini).

**Added (Review 2):** reuse-distance coefficient of variation (steady vs.
bursty reuse), longest sequential run ÷ window length, distinct-page
ratio, hot-20% share (fraction of references touching the busiest fifth
of distinct pages), cache-pressure ratio (working set ÷ cache capacity).
The first five alias a scan-with-hot-loop window and a pure scan into the
same signature ("low sequentiality, large working set"); the extension
tells them apart.

## A finding worth stating plainly: ARC dominates the label distribution

At the operating configuration this pipeline actually runs (N=4096,
k=64 — see README.md for why N moved from Review 1's 256), the
~840-window oracle label breaks down roughly as:

| Label | Share |
|---|---|
| ARC | ~64% |
| LRU | ~31% |
| LFU | ~4% |
| FIFO | ~0.7% |

(At the original N=256 granularity the ranking flips — LRU ~82%, ARC
~16% — because a short window rarely contains a full scan-then-reuse
cycle for ARC's ghost lists to exploit; see `evidence/05_class_balance.json`
for whichever configuration actually produced the evidence in this run.)
This was tested directly, not assumed: isolated probes against `hot_loop`,
`scan_with_hot_loop`, pure-Zipf and deliberately adversarial frequency
patterns all show ARC matching or beating LFU in essentially every
construction tried. That's not a bug in the generator — it reproduces the
central empirical claim of the original ARC paper, that adaptively
balancing recency and frequency dominates committing to either LRU or LFU
alone. One consequence: this project's "best static" baseline is computed
over **FIFO/LRU/LFU/ARC**, not just the original three — a meaningfully
harder, more honest bar for AdaptCache to clear than Review 1's, since
"always run ARC" is already a strong policy.

FIFO and LFU remain in the candidate set for completeness (and do win a
handful of windows — see `evidence/05_class_balance.json`), and the model
leaderboard reports macro-F1 alongside accuracy specifically so a
near-invisible minority class doesn't get hidden behind a headline
accuracy number.

## Regenerating

```bash
python -c "from pathlib import Path; from adaptcache.traces import generate_benchmark_traces; generate_benchmark_traces(Path('data'))"
```

or just run `python run_pipeline.py`, which does this as its first step
and writes `evidence/01_trace_parse.json` / `evidence/01b_phase_manifest.json`
(per-trace phase logs, used by the dashboard's Dataset tab) alongside the
`.spc` files themselves in `data/`.
