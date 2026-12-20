# PQN reproduction batch

The [paper](https://arxiv.org/pdf/2407.04811) defines the tasks. Code is pinned to [47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce). Match row numbers in plan.tsv to PBS receipts in ../analysis/tables/reproduction_jobs.csv. Only a row with a job ID indicates submission. PBS acceptance does not prove a completed run.

| Code | Paper | Design |
|---|---|---|
| a57 | Fig. 4b–c, Table 9 | Remaining 47 games × 3 seeds, 100M steps (400M frames). Reuse the 10 games at that budget when complete. |
| al | Fig. 6c | Atari-10 × 3 seeds × λ in {0, 0.3, 0.9}, 50M steps. Reuse λ=0.65. |
| an | Fig. 6a | Atari-10 × 3 seeds × {BatchNorm, no hidden normalisation}, 50M steps. Reuse LayerNorm. CrossQ is separate. |
| cr | Figs. 5b, 6b and Table 4 | Craftax RNN, 1B steps, 10 seeds per combination of three hidden normalisations and two input settings. Table 4 uses batch_norm and input normalisation on. The code implements batch_norm with BatchRenorm. |
| sm | Figs. 5c, 17 and Table 6 | Nine SMAX maps × 10 seeds, 10M steps each. Exclude 2s3z seed 0, with an existing model and log. Verify that earlier run before aggregating. |

Numbered seeds 0–2 and 0–9 follow the paper's counts. Exact original seed numbers are unknown. Training and decay budgets match. The original code rounds down to complete rollouts. No shortened test runs. The batch used RTX6000 for the first ablations and SMAX. Pending Atari and Craftax jobs request L40S. The paper used A40. Execution time is not directly comparable.

Remote outputs go under ~/RL_coursework/PQN/paper_full_v1/run_<row>/ with train.log, Hydra configuration, W&B data and models. The online W&B projects use pqn_repro_ followed by the family code. The source tree and prior experiments remain separate.

## Experiments not covered by this batch

The paper's results are broader than what can be launched with the verified configuration files. Exclusions follow the requirement to use only established paper experiments and budgets.

- Figure 5a. The references provide Baird's example, but the modified neural experiment, optimiser settings and full regularisation conditions have not been verified.
- Figure 4d. The authors estimate DQN runtime. A matching timing protocol is unverified. The batch only supplies PQN data.
- Figures 5b, 16. No new PPO Craftax runs. The released PQN MLP defaults differ from the RNN recipe, including one rollout step and four hidden layers. Appendix C describes matched architectures apart from recurrence. The MLP comparison needs reconciliation.
- Figures 5c–e, 17 and 19. SMAX covers PQN-VDN only. The SMAX network uses a dense encoder and GRU, so simply changing its environment would not supply the Overcooked CNN or the Hanabi test protocol. Dedicated multi-agent comparator configurations are missing.
- Figure 6a, d, e. CrossQ requires extra algorithmic changes. The Craftax replay-buffer variant and the exact MinAtar minibatch, epoch and learning-rate schedules per environment count were not found in the pinned source.

The pinned tree is listed at https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce/purejaxql/config/alg . Use original saved settings when interpreting W&B data. No claim of identical hardware, per-seed values or successful completion follows from PBS acceptance.

## CX3 submission record · 20 December 2026

Do not replay the submission scripts on the existing batch. This directory records the commands and files used on the cluster. They require the original remote PQN checkout at the pinned revision, Imperial PBS and the corresponding training environments. The local PQN directory is an identical source snapshot inside the coursework repository. Its parent Git commit differs from the pinned upstream commit. Do not run the login-node scripts on a local machine.

The [retry ledger](../analysis/tables/retries.csv) matches the cluster receipt file after removing its header. Its SHA-256 digest without the header is b8d6a7f92f71c1097c76ca53faf788c78a11e3c80b3ce497837e8c5488aa3f7a. The original and retry job IDs are distinct. Inspect [the joined tracker](../analysis/tables/tracker.csv).

- Row 15 is Amidar, seed 0, λ = 0. The independent diagnostic 264244.pbs-8 requests one L40S and four hours. The original attempt was 203560.pbs-8.
- After it succeeds, PBS can release the 62 other λ runs and checks 264340 (row 19 without hidden normalisation) and 264341 (row 28 with BatchNorm).
- A successful check can release 20 more runs without normalisation or 8 more runs with BatchNorm, respectively. A failed prerequisite can leave dependants unrun or removed. Reconcile the scheduler and logs before any new submission.
- Diagnostic logs are under paper_full_v1/diagnostic_l40s_15/run_15. Other retries use paper_full_v1/retry_l40s_01/run_<row>. Original directories are preserved. All retries use the same plan and budgets. GPU model is a diagnostic change. Its effect is unverified while the diagnostic waits.
- The scripts setup_retries.sh and queue_retries.sh are records of actual submissions. The retry training wrapper adds completion and non-empty model checks at the end of train.pbs. The original diagnostic uses the original script and its exit code.
- For the PPO controls, ppo_train.pbs records the CleanRL invocation and staged script layout. Use the CleanRL revision in the repository README. The original CleanRL script SHA-256 is a6963d31e4cec1e7c6e12391b65e19624e5f1dc6a9302cbbffc79d8c96e8af41.

## Baseline command pattern

For a new reproduction on an allocated GPU, use a clean output location. Set GAME to a game ID from ../analysis/tables/metadata.csv, SEED to 0, 1 or 2 and STEPS to 50000000 or 100000000. The training and decay budgets must match. Use the upstream Atari environment and run from the pinned PQN source directory. WANDB_MODE=offline allows a local run without uploading to the coursework account. The measured runs used online logging.

```bash
python -u purejaxql/pqn_atari.py +alg=pqn_atari "alg.ENV_NAME=$GAME" \
  "alg.TOTAL_TIMESTEPS=$STEPS" "alg.TOTAL_TIMESTEPS_DECAY=$STEPS" \
  NUM_SEEDS=1 "SEED=$SEED" WANDB_MODE=offline PROJECT=pqn_atari10_reproduction \
  "SAVE_PATH=./models/atari10_${STEPS}/${GAME}/seed${SEED}"
```

The software requirements in the root of the coursework repository cover analysis only. The batch wrappers record the separate cluster environments. No trained checkpoints are shipped with the analysis.
