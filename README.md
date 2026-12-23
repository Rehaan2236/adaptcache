# AdaptCache

Machine learning that picks a page-replacement policy (FIFO, LRU, LFU or ARC) for each window of a memory-access trace. The policies themselves are standard implementations; the classifier only decides which one to run.

![Dashboard overview](dashboard_screenshots/01_overview.png)

## How it works

1. Generate 15 synthetic traces with about 3.48 million references in total.
2. Label each 4,096-reference window with the policy that gives the fewest faults.
3. Extract 10 features per window, such as reuse distance, sequentiality and working-set size.
4. Compare eight classifiers with leave-one-trace-out validation and keep the best one.
5. Run the chosen model on each held-out trace, switching policies as it goes.
6. Compare the fault rate with every fixed policy and with Belady's OPT.

## Results

Recorded run with a cache size of 64 pages and a window of 4,096 references:

| Metric | Value |
|---|---|
| Best model | Random Forest |
| Mean held-out accuracy | 76.2% |
| Mean macro-F1 | 0.627 |
| Traces where it beat the best fixed policy | 13 of 15 |
| Mean fault-rate improvement over the best fixed policy | 0.065 percentage points |
| Mean gap to OPT | 6.6 percentage points |

The gain is consistent but small. ARC is already a strong fixed policy, and it is the best choice in about 64% of windows.

![Fault rates by trace](evidence/13_fault_rates.png)

## Run it

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python run_pipeline.py      # took about 14 minutes in the recorded run
pytest -q
streamlit run app.py
```

Run the pipeline before opening the dashboard. It creates the trace and model files, which are not stored in this repo.

## Design notes

- **Switching keeps history.** Rebuilding the cache on every switch made even a perfect selector lose to the best fixed policy, so recency order is carried across switches.
- **Windows are 4,096 references.** At 256, switching reacted to noise more often than to real phase changes.
- **The data is synthetic.** Trace names such as `WebSearch_1` describe the workload style. They are not the UMass/SNIA captures. See [DATASET.md](DATASET.md).

More detail: [DATASET.md](DATASET.md) | [MODELS.md](MODELS.md)
