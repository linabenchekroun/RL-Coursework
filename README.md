# Reproducing Parallelised Q-Networks

Reinforcement learning coursework on [*Simplifying Deep Temporal Difference Learning*](https://arxiv.org/pdf/2407.04811) (Gallici et al., ICLR 2025).

**[Open the results notebook](analysis/PQN_Reproduction.ipynb)** · [Browse figures](analysis/figures/README.md) · [Find numerical results](analysis/tables/README.md) · [Check paper coverage](experiments/coverage.md)

## How closely did we reproduce the Atari result?

On the ten Atari games used to estimate the full benchmark, PQN scored **174.28** and PPO scored **152.97** at 200 million frames. Both estimates fell below the values in the paper. Each method ran on ten games with three seeds per game.

| Atari-10 at 200M frames | Paper | Reproduction, mean ± sample SD | Difference from paper |
|---|---:|---:|---:|
| PQN | 191 | 174.28 ± 17.10 | −16.72 |
| PPO | 165 | 152.97 ± 26.88 | −12.03 |

![Atari-10 score against training frames for PQN and PPO](analysis/figures/50M_steps_estimate.png)

The evaluation policy matters. PQN used greedy evaluation and PPO used training returns. When we used training returns for both, the gap fell from **21.32 to 2.86 points**. The implementations also aggregate episodes differently, so the observed gap alone cannot establish an algorithmic advantage.

[Seed scores](analysis/tables/table3_200m.csv) · [Evaluation sensitivity](analysis/tables/atari10_sensitivity.csv) · [Learning curves](analysis/tables/figure4a.csv) · [Paper Table 3](https://arxiv.org/pdf/2407.04811#page=38)

## Scope of the reproduction

| Paper section | Evidence in this submission |
|---|---|
| [Figure 4a · Atari-10](analysis/figures/50M_steps_estimate.pdf) | All 60 runs at 200M frames. One environment step covers four frames. The final complete rollout ends at 199,999,488 frames. |
| [Figures 4b–d · Atari-57 and timing](analysis/tables/table9.csv) | Four of 171 runs at 400M frames. The full-suite median and the DQN timing comparison remain open. |
| [Figure 5a · Baird’s counterexample](analysis/figures/figure7a_baird.pdf) | Five conditions with ten seeds each. Removing normalisation increased value drift. The reconstruction did not recover the reported loss magnitude. |
| [Figure 5c · SMAX](analysis/figures/figure5c_smax.pdf) | All 90 PQN-VDN map and seed combinations. The final interquartile mean win rate was 88.43% (95% bootstrap interval 85.40–90.82%). The comparison methods are pending. |
| [Figures 6a and 6c · Atari ablations](analysis/tables/atari_endpoints.csv) | 30 of 60 normalisation runs and 27 of 90 additional λ runs. Only games with three validated seeds per plotted condition appear. |
| [Remaining panels and Table 2](experiments/coverage.md) | Craftax, Overcooked, Hanabi, replay, parallelism and the speed and memory comparisons remain incomplete. The coverage notes distinguish submitted experiments from missing controls. |

The [job ledger](analysis/tables/all_jobs.csv) records the Imperial CX3 snapshot on **21 December 2026 at 10:52 UTC**. Of 794 entries, 210 had finished, 250 were queued and 334 were waiting for prerequisites. No jobs were running. Some jobs contain several seeds. Replacements for 93 failed attempts count once. The archived SMAX seed and local CPU experiments are separate.

## Reproduce the analysis

The notebook includes rendered outputs. To check them from the repository root, use Python 3.11 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python analysis/rebuild.py
```

The check runs the notebook in a temporary directory using saved data. No GPU, cluster account or W&B login is required. The [analysis guide](analysis/README.md) explains interactive use, output verification and optional data refresh.

## Repository guide

| Directory | Contents |
|---|---|
| [analysis/](analysis/README.md) | Results notebook, [input data](analysis/data/README.md), [analysis code](analysis/pqn_analysis/), generated [tables](analysis/tables/README.md) and [figures](analysis/figures/README.md). |
| [experiments/](experiments/README.md) | Coursework training scripts, [additional comparisons](experiments/extension/README.md), experiment settings and submission records. |
| [PQN/](PQN/) | Unchanged [authors’ source at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce) under the [Apache 2.0 licence](PQN/LICENSE). |

## Sources and acknowledgements

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

## AI assistance

[OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI computer-use tools, assisted with reading the paper and brief, writing analysis and submission scripts, checking W&B and PBS, running local experiments, adapting controls, submitting jobs and retries, generating plots, organising the repository and drafting documentation. Reproduction values are calculated from recorded experiments.
