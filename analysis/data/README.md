# Recorded inputs

The [75-run dataset](../../experiments/pilot/robustness/curves.npz) and [extraction notes](../../experiments/pilot/robustness/README.md) support the contribution section of the notebook.

[Analysis guide](../README.md) · [Generated tables](../tables/README.md) · [Experiment settings](../../experiments/README.md)

The offline build reads the metrics here. Full training logs and model checkpoints remain on Imperial CX3. Run IDs connect the metadata to the history files.

| Location | What it contains |
|---|---|
| [raw/](raw/) and [base_runs.csv](base_runs.csv) | PQN Atari histories and run inventory. Budgets of 50M and 100M environment steps correspond to 200M and 400M frames. |
| [ppo_returns.log.gz](ppo_returns.log.gz) | Compressed PPO returns matched to [job IDs](records/ppo_submissions.csv). |
| [series/](series/) | Additional W&B histories. [al](al_runs.csv) denotes λ ablations, [an](an_runs.csv) normalisation and [sm](sm_runs.csv) SMAX. Only finished runs with valid histories enter the plots. |
| [prior.csv](prior.csv) and [nm7expil.csv](nm7expil.csv) | Metadata and win rates for the archived SMAX run on 2s3z, seed 0. |
| [baird.npz](baird.npz) and [gymnax/](gymnax/) | Local CPU measurements for Baird’s counterexample, CartPole and Acrobot. |
| [extension/](extension/) | Raw CX3 inputs for Figures 8 and 11. Each folder matches a tag in the [ledger](../tables/all_jobs.csv). Classic PQN uses JSON manifests and compressed NumPy histories. CleanRL DQN uses training logs and completion markers. Pong uses configuration, callback history, log and completion marker. |
| [table9_paper.csv](table9_paper.csv) | Published reference values, kept separate from measured scores. |

## Run records

[records/](records/) contains the [original Atari metadata](records/atari10_metadata.csv), [updated metadata](records/metadata.csv), [original CX3 plan and states](records/cx3_20261220.csv), [additional submissions](records/reproduction_jobs.csv), [retries](records/retries.csv) and [scheduler snapshot](records/cx3_live.csv). The second batch uses [separate receipts](../../experiments/extension/README.md).

To trace a result, find its `run_id` in the [Atari audit](../tables/audit.csv) or [additional history audit](../tables/extra_audit.csv). Open the corresponding CSV in `raw/` or `series/`. Its companion `.sha256` file records the checksum used during analysis.
