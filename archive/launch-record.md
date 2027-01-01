# Historical training plan and launch records

This document records the original campaign. Queue states and retry instructions refer to that campaign. The [reported experiments](../experiments/README.md) have a separate run inventory.

[Historical coverage](coverage.md) · [Additional comparisons](../experiments/extension/README.md) · [Combined tracker](../analysis/tables/all_jobs.csv)

The [exploration study](../experiments/exploration.md) documents the completed 75-run E0/E1/E4 comparison and [duration study](../experiments/duration/README.md). The recorded jobs below belong to the paper reproduction. The [Atari package snapshot](../experiments/atari-requirements.txt) records the CX3 training environment.

The [analysis notebook](../analysis/PQN_Reproduction.ipynb) uses saved histories. The files here document how the results were produced. Running the submission scripts can allocate GPUs and duplicate existing jobs.

| Experiment | Files |
|---|---|
| Original PQN and PPO runs | [PQN settings](../experiments/plan.tsv), [PQN job](../experiments/train.pbs), [PPO job](../experiments/ppo_train.pbs) and [submission records](../analysis/data/records) |
| Atari retries | [Diagnostic](../experiments/amidar15.pbs), [setup](../experiments/setup_retries.sh), [submission](../experiments/queue_retries.sh) and [replacement IDs](../analysis/data/records/retries.csv) |
| Local CPU experiments | [Baird’s counterexample](../experiments/baird.py) and [classic control](../experiments/gymnax_runs.py) |
| Additional comparisons | [Training scripts and job plans](../experiments/extension/README.md) and [CrossQ adaptation](../experiments/extension/CROSSQ.md) |

## Original batch

Of the 530 original configurations, 60 are PQN Atari-10 runs at two budgets and 30 are PPO controls. The following five families account for the remaining 440.

The [paper](https://arxiv.org/pdf/2407.04811) defines the tasks. Code is pinned to [47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce). Match row numbers in [the plan](../experiments/plan.tsv) to [PBS receipts](../analysis/data/records/reproduction_jobs.csv). Only a row with a job ID indicates submission. PBS acceptance does not prove a completed run.

| Code | Paper | Design |
|---|---|---|
| a57 | Fig. 4b–c, Table 9 | Remaining 47 games × 3 seeds, 100M steps (400M frames). Reuse the 10 games at that budget when complete. |
| al | Fig. 6c | Atari-10 × 3 seeds × λ in {0, 0.3, 0.9}, 50M steps. Reuse λ=0.65. |
| an | Fig. 6a | Atari-10 × 3 seeds × {BatchNorm, no hidden normalisation}, 50M steps. Reuse LayerNorm. CrossQ is separate. |
| cr | Figs. 5b, 6b and Table 4 | Craftax RNN, 1B steps, 10 seeds per combination of three hidden normalisations and two input settings. Table 4 uses batch_norm and input normalisation on. The code implements batch_norm with BatchRenorm. |
| sm | Figs. 5c, 17 and Table 6 | Nine SMAX maps × 10 seeds, 10M steps each. The 89 scheduled jobs and one verified archived 2s3z seed cover the full grid. |

Numbered seeds 0–2 and 0–9 follow the paper's counts. Exact original seed numbers are unknown. Training and decay budgets match. The original code rounds down to complete rollouts. No shortened test runs. The batch used RTX6000 for the first ablations and SMAX. Pending Atari and Craftax jobs request L40S. The paper used A40. Execution time is not directly comparable.

Remote outputs go under ~/RL_coursework/PQN/paper_full_v1/run_<row>/ with train.log, Hydra configuration, W&B data and models. The online W&B projects use pqn_repro_ followed by the family code. The source tree and prior experiments remain separate.

## Cluster records

The [coverage notes](coverage.md) document the local tests, the second round of submissions, and where reconstruction assumptions were necessary. The historical record below concerns the original 530 entries.

## Alien seed 0 retry · 22 December 2026

Atari-57 row 65 was moved from L40S to Quadro RTX 6000 for a hardware pilot. Job `203611.pbs-8` exited with code 1 and `CUDNN_STATUS_INTERNAL_ERROR` before saving a checkpoint. The original log remains under `paper_full_v1/run_65/`. The L40S retry `282176.pbs-8` has no dependency. It requests 8 CPUs, 32 GB host memory, one L40S and six hours. It keeps the original 100M-step training and decay budgets. Results go to `paper_full_v1/retry_l40s_01/run_65/`. The same configuration counts once in the tracker.

## CX3 submission record · 20 December 2026

Do not replay the submission scripts on the existing batch. This directory records the commands and files used on the cluster. They require the original remote PQN checkout at the pinned revision, Imperial PBS and the corresponding training environments. The local PQN directory is an identical source snapshot inside the coursework repository. Its parent Git commit differs from the pinned upstream commit. Do not run the login-node scripts on a local machine.

The [retry ledger](../analysis/data/records/retries.csv) matches the cluster receipt file after removing its header. Its SHA-256 digest without the header is 643a103e9628dd39d288778a5b11639416aa66a68425da6af854c3682468cee8. The original and retry job IDs are distinct. Inspect [the joined tracker](../analysis/tables/tracker.csv).

- Row 15 is Amidar, seed 0, λ = 0. The independent diagnostic 264244.pbs-8 requests one L40S and four hours. The original attempt was 203560.pbs-8.
- After it succeeds, PBS can release the 62 other λ runs and checks 264340 (row 19 without hidden normalisation) and 264341 (row 28 with BatchNorm).
- A successful check can release 20 more runs without normalisation or 8 more runs with BatchNorm, respectively. A failed prerequisite can leave dependants unrun or removed. Reconcile the scheduler and logs before any new submission.
- Diagnostic logs are under paper_full_v1/diagnostic_l40s_15/run_15. Other retries use paper_full_v1/retry_l40s_01/run_<row>. Original directories are preserved. All retries use the same plan and budgets. GPU model is a diagnostic change. Its effect is unverified while the diagnostic waits.
- The scripts setup_retries.sh and queue_retries.sh are records of actual submissions. The retry training wrapper adds completion and non-empty model checks at the end of train.pbs. The original diagnostic uses the original script and its exit code.
- For the PPO controls, ppo_train.pbs records the CleanRL invocation and staged script layout. Use the CleanRL revision in the repository README. The original CleanRL script SHA-256 is a6963d31e4cec1e7c6e12391b65e19624e5f1dc6a9302cbbffc79d8c96e8af41.

## Baseline command pattern

For a new reproduction on an allocated GPU, use a clean output location. Set GAME to a game ID from ../analysis/data/records/metadata.csv, SEED to 0, 1 or 2 and STEPS to 50000000 or 100000000. The training and decay budgets must match. Use the upstream Atari environment and run from the pinned PQN source directory. WANDB_MODE=offline allows a local run without uploading to the coursework account. The measured runs used online logging.

```bash
python -u purejaxql/pqn_atari.py +alg=pqn_atari "alg.ENV_NAME=$GAME" \
  "alg.TOTAL_TIMESTEPS=$STEPS" "alg.TOTAL_TIMESTEPS_DECAY=$STEPS" \
  NUM_SEEDS=1 "SEED=$SEED" WANDB_MODE=offline PROJECT=pqn_atari10_reproduction \
  "SAVE_PATH=./models/atari10_${STEPS}/${GAME}/seed${SEED}"
```

The software requirements in the root of the coursework repository cover analysis only. The batch wrappers record the separate cluster environments. No trained checkpoints are shipped with the analysis.
