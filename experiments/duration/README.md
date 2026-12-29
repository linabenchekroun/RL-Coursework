# How long should PQN repeat an exploratory action?

**Exploratory follow-up.** The initial five-game results informed the choice of Freeway and Frostbite. Repetition led the redraw control on Freeway and trailed it on Frostbite. These are contrasting case studies. They cannot establish a causal effect of reward sparsity or a universally optimal duration.

## Launch record

[Ten verified PBS submissions](jobs.csv) on 29 December 2026 cover 30 runs from commit 9ad139b. At submission, Frostbite and Freeway seed 3 were queued. Seeds 4–7 depend on successful validation of seed 3 in their respective game. These receipts record submission, not completion. Histories are stored on Imperial CX3 under `~/RL_coursework/exploration_duration_v1/GAME_sSEED/results/LAW/`. The existing 75 runs and their estimates remain unchanged.

## Comparison

| Condition | Duration law in training decisions | Expected length before interruption |
|---|---|---:|
| Existing E1 | Truncated power law μ = 2 | 3.1727 |
| mu15 | Truncated power law μ = 1.5 | 7.7043 |
| mu25 | Truncated power law μ = 2.5 | 1.7995 |
| fixed3 | Exactly three decisions | 3.0000 |

The three new conditions each use five paired seeds (3–7) on both games. Reuse the original E1 runs. A lower exponent increases the tail weight over durations 1–100. Fixed three has a similar but unequal expected duration to E1, so this comparison cannot isolate variance exactly. Each law uses its own mean in the calibrated start probability. Log actual exposure, sampled and realised duration, interruptions and throughput. Keep the same PQN architecture, optimiser, evaluation, schedule and 4,997,120 training decisions. A training decision represents four Atari frames.

For each game, report every paired difference from E1 in time-averaged greedy human-normalised score, the mean, sample SD and sign count. Report final and last-decile scores separately. Compare measured exposure throughout training and during the initial decay. Report all settings regardless of the sign of the result. The original five-game analysis stays separate. No new coordination, E4 or uncalibrated runs are part of this study.

## Reproduction

Use the Atari environment documented in [the study protocol](../exploration.md). From the repository root, run one process per condition to set the duration law before JAX compilation.

```bash
export PQN_ROOT="$PWD/PQN"
export PYTHONPATH="$PQN_ROOT:${PYTHONPATH:-}"
python experiments/duration/test_duration.py
python experiments/duration/duration.py Freeway-v5 3 mu15 ./duration-output
```

The driver imports the [three-game runner](../pilot/expanded/), adjusts its duration probabilities, cumulative distribution and mean in process memory and saves a separate duration.json for each trial. The underlying method ID remains E1. Always identify the condition by the parent folder and duration.json. To run the CPU smoke test, substitute Breakout-MinAtar for the game. The smoke test uses 16 rollouts and does not enter the results.

For PBS, copy duration.py and duration.pbs together with adapter.py, sampler.py, run.py and check.py from ../pilot/expanded into separate job folders with SHA256SUMS. Submit with GAME and SEED set. Each job runs all three conditions with the order rotated by seed. Ten jobs request one L40S each for at most 45 minutes (7.5 GPU-hours combined). This ceiling is distinct from actual GPU usage. Validate seed 3 per game before releasing its other seeds.
