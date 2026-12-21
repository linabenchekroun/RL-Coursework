# Additional experiments

[Training overview](../README.md) · [Paper coverage](../coverage.md) · [Combined job ledger](../../analysis/tables/all_jobs.csv)

Each plan is a tab-separated list of training configurations. Join the first column (`tag`) to the matching receipt file to find the PBS job ID. The [ledger](../../analysis/tables/all_jobs.csv) resolves dependencies and the most recent recorded state. A receipt confirms submission. A result requires a complete validated history.

| Comparison | Plan | Receipts | Training code |
|---|---|---|---|
| Classic control, MinAtar, exploration and Craftax MLP | [82 jobs](extra.tsv) | [IDs](jobs.tsv) | [run.py](run.py) and [train.pbs](train.pbs) |
| DQN and Pong timing | [26 jobs](timing.tsv) | [IDs](timing_jobs.tsv) | [pong.py](pong.py) and [timing.pbs](timing.pbs) |
| Craftax PPO, SMAX, Overcooked and Hanabi | [116 jobs](main.tsv) | [IDs](main_jobs.tsv) | [main_run.py](main_run.py) and [main.pbs](main.pbs) |
| CrossQ-style normalisation and replay | [40 jobs](variants.tsv) | [IDs](variant_jobs.tsv) | [variants.py](variants.py) and [variant.pbs](variant.pbs) |

The 264 jobs cover 986 seed trials. The [source list](sources.json), [preparation script](prepare.py) and [compatibility adapter](compatible.py) document external implementations. The [CrossQ method note](CROSSQ.md) describes the reconstruction, tests and limitations.

The submission scripts record the cluster workflow. Running them can allocate GPU time. For offline reproduction, use the [analysis guide](../../analysis/README.md).
