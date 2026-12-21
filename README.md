# Exploration in Parallelised Q-Networks

Imperial College London · Reinforcement Learning for Bioengineers (BIOE70077)

**Research question** — Can temporal persistence and coordination across parallel environments improve PQN’s sample efficiency and final performance on Atari while preserving its computational simplicity?

[Study design](experiments/exploration.md) · [Results notebook](analysis/PQN_Reproduction.ipynb) · [Figure gallery](analysis/figures/README.md) · [Numerical results](analysis/tables/README.md) · [Paper coverage](experiments/coverage.md)

## Why study exploration in PQN?

In [*Simplifying Deep Temporal Difference Learning*](https://arxiv.org/pdf/2407.04811), Gallici et al. (ICLR 2025) use network normalisation and parallel experience collection to train Q-networks without experience replay or a separate target network. In the [original Atari implementation](PQN/purejaxql/pqn_atari.py), 128 training environments each collect 32 transitions per rollout. PQN computes λ-return targets once, trains on shuffled minibatches and discards the rollout.

The ε-greedy policy makes a fresh exploration decision at each step in each environment. This can interrupt actions that need several steps to reach a new state. Across environments, independent draws can also concentrate exploration on a few actions at a given step.

## Proposed exploration study

The study varies the behaviour policy while keeping the network, optimiser and λ-return update fixed.

- **Temporal persistence** adapts [Dabney et al.’s εz-greedy policy](https://openreview.net/pdf?id=ONBPHFZ7zG4). Each environment repeats a sampled action for a random duration. Its counter carries across rollouts and resets at episode boundaries. The proposed pilot uses a truncated power law with μ = 2 over 1–100 agent decisions.
- **Coordinated sampling** assigns shuffled blocks of actions only to environments starting exploration on the same step. Each environment retains a uniform chance of receiving each action. Environments already repeating an action continue uninterrupted.

The **2 × 2 design** tests each change separately and their interaction.

| Condition | Exploratory action duration | Action selection at exploration starts | Evidence |
|---|---|---|---|
| E0 · Original PQN | One decision | Independent | 30 baseline runs available |
| E1 · Persistent | Random duration | Independent | Proposed |
| E2 · Coordinated | One decision | Balanced across new starts | Proposed |
| E3 · Combined | Random duration | Balanced across new starts | Proposed |

**Fair comparison.** An environment can start exploring with probability ε only when it is free to choose a new action. Repeating actions can therefore increase the fraction of decisions spent exploring (ρ) even when ε stays fixed. The [study protocol](experiments/exploration.md) proposes calibrating start probabilities and measuring ρ throughout training, with the same training budget and greedy evaluation policy across conditions.

**What would count as an improvement?** The primary comparison is E3 against E0 on the area under the human-normalised greedy return curve. Final return and training time are separate outcomes. More diverse action choices alone cannot establish broader state coverage or faster learning.

**Current evidence.** The results below cover the baseline and supporting reproductions. E1–E3 have yet to be implemented and tested.

## Figure 4 · Atari performance and compute

### Figure 4a · Primary reproduction

Each method ran on ten games with seeds 0, 1 and 2. The score estimates the wider Atari benchmark from these ten games. The table reports the last shared evaluation at 199,999,488 frames, after rounding the 50M-step budget down to complete rollouts.

| Atari-10 at 200M frames | Paper | Reproduction, mean ± sample SD | Difference from paper |
|---|---:|---:|---:|
| PQN | 191 | 174.28 ± 17.10 | −16.72 |
| PPO | 165 | 152.97 ± 26.88 | −12.03 |

![Atari-10 score against training frames for PQN and PPO](analysis/figures/50M_steps_estimate.png)

The evaluation policy matters. PQN used greedy evaluation and PPO used training returns. When we used training returns for both, the gap fell from **21.32 to 2.86 points**. The implementations also aggregate episodes differently, so the observed gap alone cannot establish an algorithmic advantage.

[Seed scores](analysis/tables/table3_200m.csv) · [Evaluation sensitivity](analysis/tables/atari10_sensitivity.csv) · [Learning curves](analysis/tables/figure4a.csv) · [Paper Table 3](https://arxiv.org/pdf/2407.04811#page=38)

### Figures 4b–d · Wider benchmark and timing

The [400M-frame comparison](analysis/tables/table9.csv) has four of 171 PQN runs. Only Amidar has all three seeds. A full-suite median would be premature. The 30 shorter PQN runs averaged [1.57 hours each](analysis/tables/runtime_hours.csv) on one NVIDIA L40S per run on Imperial CX3, including logging. The missing DQN controls prevent a speedup claim.

## Figure 5 · Stability and multi-agent learning

### Figure 5a · Baird’s counterexample

Across ten paired initialisations, the mean squared TD error in the last 100 transitions was **0.030 ± 0.033 with LayerNorm** and **10.19 ± 20.26 without normalisation** (mean ± sample SD). The large spread matters. Some unnormalised runs drifted substantially, and the reconstruction did not recover the paper’s loss magnitude. [Diagnostics](analysis/tables/baird.csv) · [Implementation](experiments/baird.py)

![Squared TD error and value drift in five Baird conditions](analysis/figures/figure7a_baird.png)

### Figure 5c · SMAX

Across nine maps and ten seeds per map, PQN-VDN reached a win-rate interquartile mean of **88.43%** at 9,830,400 steps (pointwise 95% bootstrap interval 85.40–90.82%). The [map results](analysis/tables/smax_win_rates.csv) show variation hidden by the aggregate. The [curve](analysis/tables/smax_iqm.csv) includes one archived 2s3z seed. QMIX, VDN and MAPPO comparisons are pending.

![PQN-VDN win rate with a bootstrap interval on nine SMAX maps](analysis/figures/figure5c_smax.png)

The Craftax, Overcooked and Hanabi comparisons in Figures 5b, 5d and 5e remain incomplete. These tasks provide context for PQN’s behaviour across environments. The exploration study uses Atari.

## Figure 6 · What changes PQN’s behaviour?

### Figures 6a and 6c · Normalisation and λ

The [per-game results](analysis/tables/atari_endpoints.csv) cover 30 of 60 additional normalisation runs and 27 of 90 additional λ runs. Each plotted condition has three seeds per game. Bowling improved at λ = 0.9 relative to 0.65, while NameThisGame moved in the opposite direction. This is a reason to report per-game effects and hold λ fixed in the exploration study.

| Final evaluation return, mean ± sample SD | λ = 0.65 | λ = 0.9 |
|---|---:|---:|
| Bowling | 29.54 ± 1.63 | 72.38 ± 10.00 |
| NameThisGame | 17,457.50 ± 2,602.80 | 8,745.42 ± 3,383.93 |
| Qbert | 22,803.35 ± 441.15 | 23,297.95 ± 2,566.13 |

![Available normalisation comparisons across Atari-10](analysis/figures/figure6a_partial.png)

![Four lambda values on the three Atari games with complete seed groups](analysis/figures/figure6c_partial.png)

### Figure 6e · Parallel environments

The [MinAtar sweep](experiments/extension/extra.tsv) varies the number of environments. It could help interpret the role of parallelism, but its results are pending. E0–E3 keep the environment count fixed at 128 to isolate action selection. The [CrossQ adaptation](experiments/extension/CROSSQ.md), Craftax input normalisation and replay experiments are separate reproduction work.

## Supporting evidence and limitations

- [Individual Atari seeds and SMAX maps](analysis/figures/README.md) show variability behind the averages. [Classic control](analysis/tables/figure8_pqn.csv) checks the local CPU implementation. [Figure 13](analysis/figures/figure13_reference.pdf) uses published values for an arithmetic check.
- The [panel audit](experiments/coverage.md) records deviations and missing comparisons. The [job ledger](analysis/tables/all_jobs.csv) covers the original reproduction and additional comparisons. The queued Figure 15 jobs change ε over time. They do not implement E1–E3.
- At the saved CX3 snapshot on 21 December 2026 at 10:52 UTC, 210 of 794 entries were finished, 250 queued and 334 held. The [93 retries](analysis/data/records/retries.csv) replace failed attempts. Some entries contain multiple seeds. Local CPU runs and the archived SMAX seed are separate.

## Reproduce the analysis

The notebook includes rendered outputs. To check them from the repository root, use Python 3.11 in a fresh environment.

```bash
python -m pip install -r requirements.txt
python analysis/rebuild.py
```

The check runs the notebook in a temporary directory using saved data. No GPU, cluster account or W&B login is required. The [analysis guide](analysis/README.md) explains interactive use, output verification and optional data refresh.

### Run the original Atari baseline

The [Atari configuration](PQN/purejaxql/config/alg/pqn_atari.yaml) and [run metadata](analysis/data/records/metadata.csv) record the settings for each seed. The analysis dependencies above are separate from GPU training. For a Linux CUDA environment use Python 3.11.18 and the [CX3 package snapshot](experiments/atari-requirements.txt). The pinned JAX CUDA wheel requires the JAX archive. The environment snapshot was collected after training and has not been rebuilt from scratch.

Run the following from the repository root in a **separate training environment on an allocated GPU**. This example runs one full baseline seed and writes to a new directory. Replace Amidar and seed 0 with the game and seed in the run metadata for other runs.

```bash
python -m pip install -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html -r experiments/atari-requirements.txt
python -m pip install --no-deps -e ./PQN
out=$(mktemp -d "$PWD/pqn-run.XXXXXXXX")
WANDB_DIR="$out" python -u PQN/purejaxql/pqn_atari.py +alg=pqn_atari \
  alg.ENV_NAME=Amidar-v5 alg.TOTAL_TIMESTEPS=50000000 \
  alg.TOTAL_TIMESTEPS_DECAY=50000000 NUM_SEEDS=1 SEED=0 \
  WANDB_MODE=offline PROJECT=pqn_atari10_reproduction \
  SAVE_PATH="$out/models" hydra.run.dir="$out/hydra"
```

This uses offline logging for portability. The original runs logged to W&B online. The [study protocol](experiments/exploration.md) specifies the proposed changes and pilot checks. E1–E3 do not yet have runnable training commands. The current repository documents work in progress.

## Repository guide

| Directory | Contents |
|---|---|
| [analysis/](analysis/README.md) | Results notebook, [input data](analysis/data/README.md), [analysis code](analysis/pqn_analysis/), generated [tables](analysis/tables/README.md) and [figures](analysis/figures/README.md). |
| [experiments/](experiments/README.md) | Coursework training scripts, [additional comparisons](experiments/extension/README.md), experiment settings and submission records. |
| [PQN/](PQN/) | Unchanged [authors’ source at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce) under the [Apache 2.0 licence](PQN/LICENSE). |

## Sources and acknowledgements

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

The [training notes](experiments/coverage.md) list additional source revisions. The [CrossQ adaptation](experiments/extension/CROSSQ.md) includes the [MIT licence](experiments/extension/CROSSQ_LICENSE). The exploration proposal builds on [Dabney, Ostrovski and Barreto, *Temporally-Extended ε-Greedy Exploration* (ICLR 2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4).

## AI assistance

[OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI computer-use tools, assisted with reading the paper and brief, writing analysis and submission scripts, checking W&B and PBS, running local experiments, adapting controls, submitting jobs and retries, generating plots, organising the repository and drafting documentation. OpenAI’s PDF tools in Codex helped review the coursework brief. Codex also helped document the proposed exploration controls and validation plan. Reproduction values are calculated from recorded experiments.
