# Reproducing Parallelised Q-Networks (PQN)

How closely can we reproduce the results of [Gallici et al., *Simplifying Deep Temporal Difference Learning* (ICLR 2025)](https://arxiv.org/pdf/2407.04811)? The main comparison tests PQN against PPO on ten Atari games at the same training budget. Additional experiments examine the full Atari suite, normalisation, the return parameter λ, Craftax and multi-agent learning in SMAX.

[Results notebook](analysis/Atari10_Results_Analysis.ipynb) · [Figure gallery](analysis/figures/README.md) · [Run tracker](analysis/tables/all_jobs.csv) · [Experiment settings](experiments/README.md)

## Main result

**The Atari-10 comparison is complete.** Across three seeds, PQN scored 21.32 points higher than PPO at the last common training frame. Both scores fell below the published values. [Figure 4a](https://arxiv.org/pdf/2407.04811#page=9) and [Table 3](https://arxiv.org/pdf/2407.04811#page=38) show the comparison used as a reference.

| Atari-10 at 200M frames | Paper | Reproduction, mean ± sample SD | Difference from paper |
|---|---:|---:|---:|
| PQN | 191 | 174.28 ± 17.10 | −16.72 |
| PPO | 165 | 152.97 ± 26.88 | −12.03 |

![Atari-10 score against training frames for PQN and PPO](analysis/figures/50M_steps_estimate.png)

Each method ran on ten games with three seeds per game. One Atari environment step represents four frames. The 50M-step training budget ends at 199,999,488 frames after rounding down to complete rollouts. The curves show an estimate of the Atari-57 median from ten games. The full benchmark still needs runs on all 57 games. PQN uses a greedy evaluation policy and PPO uses the training policy, so the difference cannot be attributed to the algorithm alone.

[Per-seed scores](analysis/tables/table3_200m.csv) · [Matched training curves](analysis/tables/figure4a.csv) · [Per-game results](analysis/tables/atari_endpoints.csv)

## Main paper progress

[Figures 4–6, panel by panel](experiments/coverage.md) · [Job IDs and dependencies](analysis/tables/all_jobs.csv) · [Original batch](analysis/tables/tracker.csv)

**Imperial CX3 on 21 December 2026 at 10:52 UTC (14:52 Dubai)** — 210 finished, 0 running, 250 queued and 334 waiting for prerequisites. The 794 entries include 530 original configurations and 264 additional jobs, some with multiple seeds. Retries count once. The archived SMAX seed and local CPU results are separate.

| Main comparison | What is available now |
|---|---|
| 4 · Atari | [Atari-10](analysis/figures/50M_steps_estimate.png) has all 60 runs. [Atari-57](analysis/tables/table9.csv) has 4 of 171 runs. GPU timing comparisons await the DQN controls. |
| 5a · Stability | [Baird’s counterexample](analysis/figures/figure7a_baird.png) has all 50 local runs. The unnormalised values drifted further. We did not recover the paper’s loss magnitude. |
| 5b–e · Craftax and multi-agent tasks | [SMAX PQN-VDN](analysis/figures/figure5c_smax.png) covers all 90 map–seed pairs. The final interquartile mean win rate was **88.43%** (95% bootstrap interval 85.40–90.82%). The SMAX comparison methods, Craftax, Overcooked and Hanabi are pending. |
| 6 · Ablations | [Normalisation](analysis/figures/figure6a_partial.png) has 30 of 60 original alternatives. [λ](analysis/figures/figure6c_partial.png) has 27 of 90. The [CrossQ-style Atari adaptation](experiments/extension/CROSSQ.md), Craftax input normalisation and replay, and MinAtar parallelism have submitted jobs. |

**How much does evaluation matter?** The [independent recalculation](analysis/tables/atari10_sensitivity.csv) matches all 12,207 shared frames per seed. Switching PQN from greedy evaluation to its recorded training returns changes its score from 174.28 to 155.82, compared with 152.97 for PPO. Aggregation differs, and only three seeds are available.

All 93 failed Atari attempts have [replacement job IDs](analysis/tables/retries.csv). The first retry is queued for an L40S GPU. The other 92 depend on earlier retries succeeding. The fix still needs a successful GPU run. The [coverage notes](experiments/coverage.md) explain timing, hardware, missing comparisons and reconstructed settings.

## Reproduce the figures

The [notebook](analysis/Atari10_Results_Analysis.ipynb) includes the rendered results. To regenerate them, use Python 3.11 and install the [analysis dependencies](requirements.txt) in a dedicated environment from the repository root.

```bash
python -m pip install -r requirements.txt
```

For an independent check from the repository root, install the notebook client in your analysis environment and run the following.

```bash
python -m pip install nbclient==0.10.2 nbformat==5.10.4
python analysis/rebuild.py
```

This runs a fresh kernel in a temporary directory containing only inputs. It compares numeric tables and PNG pixels with the stored results and checks that every PDF was created. Renderer differences can change pixels across platforms. The optional `--write` flag publishes a new build in place of the comparison.

Open the notebook in VS Code or Jupyter, select that environment, restart the kernel and choose **Run All** with `analysis/` as the working directory. This reads included data and creates [PNG and PDF figures](analysis/figures/) and [CSV tables](analysis/tables/). The offline analysis requires no W&B account, GPU or scheduler access. It does not submit training jobs.

<details>
<summary>Refresh from W&B and CX3</summary>

From the root, with the analysis environment active, run the following and then rerun the notebook.

```bash
python analysis/refresh.py --cx3-user YOUR_IMPERIAL_USERNAME
python analysis/collect.py YOUR_IMPERIAL_USERNAME
```

The refresh reads original W&B histories and checks PBS states across both batches. The collector copies only complete result folders for the additional jobs, checks their job IDs and metrics and keeps them under `analysis/data/extension/`. The notebook recognises validated folders in the ledger. The new comparisons still require protocol-specific analysis when those files arrive. Live refresh requires access to the original W&B projects and an authenticated Imperial SSH connection. Omit the username option to check W&B only. The notebook falls back to the saved scheduler snapshot when no newer report is available. PBS history expires, so verify missing jobs against their training logs before considering another submission. The dated table above is a fixed snapshot.

</details>

## Repository and attribution

| Location | Contents |
|---|---|
| [PQN/](PQN/) | Unmodified [upstream implementation at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce), including its [Apache 2.0 licence](PQN/LICENSE). |
| [experiments/](experiments/) | Cluster scripts, [440 original additional runs](experiments/plan.tsv) and the [264-job extension](experiments/extension/). The other 90 original configurations are the two PQN Atari-10 budgets and the PPO baseline. |
| [analysis/](analysis/) | Coursework notebook, validation, plotting and status tracking. [Recorded data](analysis/data/) include per-update metrics and the PPO return logs. Original console logs and checkpoints remain on CX3. |

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

## AI assistance

[OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI computer-use tools, assisted with reading the paper and brief, writing analysis and submission scripts, checking W&B and PBS, running local experiments, adapting controls, submitting jobs and retries, generating plots, organising the repository and drafting documentation. Reproduction values are calculated from recorded experiments.
