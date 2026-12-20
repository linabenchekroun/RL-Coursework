# Reproducing Parallelised Q-Networks (PQN)

How closely can we reproduce the results of [Gallici et al., *Simplifying Deep Temporal Difference Learning* (ICLR 2025)](https://arxiv.org/pdf/2407.04811)? The main comparison tests PQN against PPO on ten Atari games at the same training budget. Additional experiments examine the full Atari suite, normalisation, the return parameter λ, Craftax and multi-agent learning in SMAX.

[Results notebook](analysis/Atari10_Results_Analysis.ipynb) · [All nine figures](analysis/figures/README.md) · [Run tracker](analysis/tables/tracker.csv) · [Experiment settings](experiments/README.md)

## Main result

**The Atari-10 comparison is complete.** Across three seeds, PQN scored 21.32 points higher than PPO at the last common training frame. Both scores fell below the published values. [Figure 4a](https://arxiv.org/pdf/2407.04811#page=9) and [Table 3](https://arxiv.org/pdf/2407.04811#page=38) show the comparison used as a reference.

| Atari-10 at 200M frames | Paper | Reproduction, mean ± sample SD | Difference from paper |
|---|---:|---:|---:|
| PQN | 191 | 174.28 ± 17.10 | −16.72 |
| PPO | 165 | 152.97 ± 26.88 | −12.03 |

![Atari-10 score against training frames for PQN and PPO](analysis/figures/50M_steps_estimate.png)

Each method ran on ten games with three seeds per game. One Atari environment step represents four frames. The 50M-step training budget ends at 199,999,488 frames after rounding down to complete rollouts. The curves show an estimate of the Atari-57 median from ten games. The full benchmark still needs runs on all 57 games. PQN uses a greedy evaluation policy and PPO uses the training policy, so the difference cannot be attributed to the algorithm alone.

[Per-seed scores](analysis/tables/table3_200m.csv) · [Matched training curves](analysis/tables/figure4a.csv) · [Per-game results](analysis/tables/atari_endpoints.csv)

## What has run?

**Imperial CX3 · 20 December 2026 at 18:04 UTC** — 163 of 530 planned configurations finished. Each configuration is one task, seed, budget and set of algorithm settings. A retry keeps its original row.

| Paper comparison | What this project runs | Finished | Queued | Held | Planned |
|---|---|---:|---:|---:|---:|
| [4a, 14 · Atari-10](analysis/figures/figure14.png) | PQN and PPO, 200M frames each | 60 | 0 | 0 | 60 |
| 4b–c, Table 9 · Atari-57 | PQN, first 10 games at 400M frames | 4 | 26 | 0 | 30 |
| 4b–c, Table 9 · Atari-57 | PQN, remaining 47 games at 400M frames | 0 | 141 | 0 | 141 |
| [6a · Normalisation](analysis/figures/figure6a_partial.png) | BatchNorm and no hidden normalisation | 30 | 0 | 30 | 60 |
| [6c · Return parameter](analysis/figures/figure6c_partial.png) | λ = 0, 0.3 and 0.9 | 27 | 1 | 62 | 90 |
| 5b, 6b, 16 · Craftax | PQN-RNN, six normalisation settings at 1B steps | 0 | 60 | 0 | 60 |
| [5c, 17 · SMAX](analysis/figures/figure17_smax.png) | PQN-VDN, nine maps at 10M steps | 42 | 47 | 0 | 89 |
| **Total** | | **163** | **275** | **92** | **530** |

- **Queued** means PBS accepted the job and it is waiting to start. **Held** means a prerequisite must finish successfully first. No jobs were running at the time above.
- **93 original Atari attempts failed** with a cuDNN error on RTX6000 GPUs. All have a retry ID. The Amidar L40S retry is queued. The other 92 retries are held. The fix remains unconfirmed. [Retry dependencies](experiments/README.md#cx3-submission-record--20-december-2026) · [Job IDs](analysis/tables/retries.csv)
- The 200M-frame PQN baseline already provides LayerNorm and λ = 0.65 for Figures 6a and 6c. Those 30 runs count once. The 400M-frame runs use a separate training schedule.
- The SMAX plot also includes one previously completed 2s3z run. This gives **43 of 90** map–seed pairs for analysis. Only 89 were part of the new plan.

<details>
<summary>What can be concluded from the incomplete experiments?</summary>


| Question | Evidence and remaining work |
|---|---|
| Does the result extend to all 57 Atari games? | [Four of 171 runs](analysis/tables/table9.csv) have finished. Only Amidar has all three seeds. Its mean return was 1,603.42 versus 1,408.15 in the paper. Bowling has seed 0 only. The aggregate median and score profile need the other 167 runs. |
| Which normalisation works best? | BatchNorm has three seeds for seven games. No hidden normalisation has three seeds for the other three games. No game has all three settings yet. |
| Does λ = 0.65 perform best? | Only Bowling, NameThisGame and Qbert have all four settings. This subset cannot establish the ten-game ranking. |
| How does PQN perform in SMAX and Craftax? | [SMAX results](analysis/tables/smax_win_rates.csv) cover four or five seeds per map. The nine-map interquartile mean awaits ten seeds per map. All six Craftax conditions are waiting. |

</details>

<details>
<summary>Which paper experiments are outside this plan?</summary>

The [paper](https://arxiv.org/pdf/2407.04811) covers more than the submitted runs. These comparisons have **no outstanding job** in the plan. Published scores are labelled separately from observations.

- **Theory and smaller benchmarks** — Baird’s counterexample, DeepSea, classic control, MinAtar and the parallel-environment sweep (Figures 5a, 6e and 7–10).
- **Atari variants and timing** — DQN speed estimates, Pong timing, the Dopamine protocol, Rainbow training, CrossQ and the high-exploration policy study (Figures 4d, 6a and 11–15). The [runtime table](analysis/tables/runtime_hours.csv) covers PQN wall time only.
- **Craftax and other multi-agent comparisons** — PPO-RNN, MLP and replay-buffer variants, SMAX comparator algorithms and buffer scaling, Overcooked and Hanabi (Figures 5b–e, 6d and 16–19).

</details>

## Reproduce the figures

The [notebook](analysis/Atari10_Results_Analysis.ipynb) includes the rendered results. To regenerate them, use Python 3.11 and install the [analysis dependencies](requirements.txt) in a dedicated environment from the repository root.

```bash
python -m pip install -r requirements.txt
```

Open the notebook in VS Code or Jupyter, select that environment, restart the kernel and choose **Run All** with `analysis/` as the working directory. This reads included data and creates [PNG and PDF figures](analysis/figures/) and [CSV tables](analysis/tables/). The offline analysis requires no W&B account, GPU or scheduler access. It does not submit training jobs.

<details>
<summary>Refresh from W&B and CX3</summary>

From the root, with the analysis environment active, run the following and then rerun the notebook.

```bash
python analysis/refresh.py --cx3-user YOUR_IMPERIAL_USERNAME
```

Live refresh requires access to the original W&B projects and an authenticated Imperial SSH connection. Omit the username option to check W&B only. The notebook falls back to the saved scheduler snapshot when no newer report is available. PBS history expires, so verify missing jobs against their training logs before considering another submission. The dated table above is a fixed snapshot.

</details>

## Repository and attribution

| Location | Contents |
|---|---|
| [PQN/](PQN/) | Unmodified [upstream implementation at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce), including its [Apache 2.0 licence](PQN/LICENSE). |
| [experiments/](experiments/) | Cluster scripts, settings and [440 additional runs](experiments/plan.tsv). The other 90 configurations are the two PQN Atari-10 budgets and the PPO baseline. |
| [analysis/](analysis/) | Coursework notebook, validation, plotting and status tracking. [Recorded data](analysis/data/) include per-update metrics and the PPO return logs. Original console logs and checkpoints remain on CX3. |

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

## AI assistance

[OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI computer-use tools, assisted with reading the paper and brief, writing analysis and submission scripts, checking W&B and PBS, submitting retries, generating plots, organising the repository and drafting documentation. Reproduction values are calculated from recorded experiments.
