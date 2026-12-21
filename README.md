# Temporal and coordinated exploration in Parallelised Q-Networks

Imperial College London · Reinforcement Learning for Bioengineers (BIOE70077)

[Study design](experiments/exploration.md) · [Results notebook](analysis/PQN_Reproduction.ipynb) · [Figure gallery](analysis/figures/README.md) · [Numerical results](analysis/tables/README.md) · [Paper coverage](experiments/coverage.md)

## Research objective

The study examines how two changes to exploration affect the sample efficiency and final performance of Parallelised Q-Networks (PQN) on Atari. The first extends exploratory actions over time. The second coordinates action selection across parallel environments. We will measure the computational cost of each change using training time and throughput.

**Current status.** All 30 PQN baseline runs on Atari-10 are complete. The three exploration variants have yet to be implemented or evaluated. The results below concern the reproduction of [Gallici et al. (ICLR 2025), *Simplifying Deep Temporal Difference Learning*](https://arxiv.org/pdf/2407.04811).

## Method and experimental design

The [original Atari implementation](PQN/purejaxql/pqn_atari.py) collects 32 transitions from each of 128 parallel training environments per rollout. PQN uses LayerNorm and learns from the current rollout without experience replay or a separate target network. It computes λ-return targets once per rollout, then updates the network using shuffled minibatches.

The baseline ε-greedy policy samples independently across time and environments. Independent decisions can interrupt sustained exploration. Simultaneous random draws can also produce an uneven distribution of actions across environments. The proposed 2 × 2 factorial design tests each mechanism separately and estimates their interaction.

| Condition | Duration of an exploratory action | Action selection at initiation |
|---|---|---|
| E0 · Original PQN | One decision | Independent uniform draws |
| E1 · Temporal persistence | Random duration | Independent uniform draws |
| E2 · Coordination | One decision | Balanced across environments |
| E3 · Combined | Random duration | Balanced across environments |

**Temporal persistence** adapts [Dabney et al.’s εz-greedy policy](https://openreview.net/pdf?id=ONBPHFZ7zG4). The proposed pilot samples durations from a truncated power law with exponent μ = 2 over 1–100 decisions. Each environment maintains its own counter across rollouts and resets it at episode boundaries.

**Coordination** assigns actions in randomly shuffled blocks to environments initiating exploration at the same step. Each action has equal marginal probability for each participating environment. Ongoing exploratory sequences continue uninterrupted.

**Controls.** Persistence can increase the fraction of decisions spent exploring (ρ) at a fixed initiation probability (ε). The [protocol](experiments/exploration.md) specifies how to calibrate ε and measure ρ. The network, optimiser, λ-return update, training budget and greedy evaluation policy remain fixed across conditions.

**Primary hypothesis.** E3 will achieve a larger area under the human-normalised greedy return curve than E0 over the same number of environment steps. Secondary outcomes include final return, action diversity, observation coverage and computational cost.

## Figure 4 · Atari performance and computational cost

### Figure 4a · Atari-10 baseline

We trained PQN and Proximal Policy Optimisation (PPO) on ten games with seeds 0, 1 and 2, giving 30 runs per method. The Atari-10 score estimates the median human-normalised score on Atari-57. Rounding the 50 million training steps down to complete rollouts gave a final shared evaluation at 199,999,488 frames.

| Atari-10 at 200M frames | Paper | Reproduction, mean ± sample SD | Difference from paper |
|---|---:|---:|---:|
| PQN | 191 | 174.28 ± 17.10 | −16.72 |
| PPO | 165 | 152.97 ± 26.88 | −12.03 |

![Atari-10 score against training frames for PQN and PPO](analysis/figures/50M_steps_estimate.png)

The difference between mean scores was **21.32 points** when comparing greedy PQN evaluation with PPO training returns. Using training returns for both methods reduced the difference to **2.86 points**. Differences in episode aggregation and the small number of seeds limit attribution of the observed gap to the learning algorithm.

[Seed scores](analysis/tables/table3_200m.csv) · [Evaluation sensitivity](analysis/tables/atari10_sensitivity.csv) · [Learning curves](analysis/tables/figure4a.csv) · [Paper Table 3](https://arxiv.org/pdf/2407.04811#page=38)

### Figures 4b–d · Atari-57 and runtime

At 400 million frames, [four of 171 runs](analysis/tables/table9.csv) are available. Only Amidar has all three seeds, so we omit the full-suite median. At 200 million frames, the 30 PQN runs averaged [1.57 hours per run](analysis/tables/runtime_hours.csv) on a single NVIDIA L40S on Imperial CX3, including logging. The DQN timing comparison remains incomplete.

## Figure 5 · Stability and multi-agent learning

### Figure 5a · Baird’s counterexample

Across ten paired initialisations, the mean squared temporal-difference error over the final 100 transitions was **0.030 ± 0.033 with LayerNorm** and **10.19 ± 20.26 without normalisation** (mean ± sample SD). The unnormalised runs showed substantial variation. The reconstruction did not reproduce the magnitude of the loss reported in the paper.

[Diagnostics](analysis/tables/baird.csv) · [Implementation](experiments/baird.py)

![Squared TD error and value drift in five Baird conditions](analysis/figures/figure7a_baird.png)

### Figure 5c · SMAX

At 9,830,400 steps, the interquartile mean win rate for PQN-VDN was **88.43%** (pointwise 95% bootstrap interval 85.40–90.82%). The [analysis](analysis/tables/smax_iqm.csv) covers [nine maps with ten seeds each](analysis/tables/smax_win_rates.csv), including one archived run on 2s3z. Results for QMIX, VDN and MAPPO are pending.

![PQN-VDN win rate with a bootstrap interval on nine SMAX maps](analysis/figures/figure5c_smax.png)

The Craftax, Overcooked and Hanabi comparisons in Figures 5b, 5d and 5e remain incomplete.

## Figure 6 · PQN ablations

### Figures 6a and 6c · Normalisation and λ-returns

The [per-game results](analysis/tables/atari_endpoints.csv) cover 30 of 60 additional normalisation runs and 27 of 90 additional λ runs. Three games have all four λ settings. Increasing λ from 0.65 to 0.9 raised the mean return on Bowling and lowered it on NameThisGame. The exploration study retains the baseline value of λ = 0.65 across games.

| Final evaluation return, mean ± sample SD | λ = 0.65 | λ = 0.9 |
|---|---:|---:|
| Bowling | 29.54 ± 1.63 | 72.38 ± 10.00 |
| NameThisGame | 17,457.50 ± 2,602.80 | 8,745.42 ± 3,383.93 |
| Qbert | 22,803.35 ± 441.15 | 23,297.95 ± 2,566.13 |

![Available normalisation comparisons across Atari-10](analysis/figures/figure6a_partial.png)

![Four lambda values on the three Atari games with complete seed groups](analysis/figures/figure6c_partial.png)

### Figure 6e · Parallel environments

The [MinAtar experiment](experiments/extension/extra.tsv) varies the number of parallel environments. Results are pending. The exploration study holds this number at 128 to isolate the effect of action selection.

## Scope and limitations

The [reproduction audit](experiments/coverage.md) documents incomplete comparisons, including the [CrossQ adaptation](experiments/extension/CROSSQ.md), and deviations from the published methods. The Figure 15 experiments vary the ε schedule independently of the proposed E1–E3 study.

The [figure gallery](analysis/figures/README.md) includes individual Atari runs, SMAX maps and [classic control results](analysis/tables/figure8_pqn.csv). [Figure 13](analysis/figures/figure13_reference.pdf) recalculates published scores from Table 9.

<details>
<summary>Imperial CX3 job records · 21 December 2026, 10:52 UTC</summary>

The [job ledger](analysis/tables/all_jobs.csv) records 210 completed, 250 queued and 334 held entries. The [93 retries](analysis/data/records/retries.csv) replace failed attempts. Some jobs contain multiple seeds. The ledger excludes local CPU runs and the archived SMAX seed.

</details>

## Reproducing the results

### Offline analysis

From the repository root, run the following commands in a fresh Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python analysis/rebuild.py
```

The script executes the notebook in a temporary directory and verifies the figures and tables against the saved outputs. It requires no GPU, cluster access or Weights & Biases (W&B) account. The [analysis guide](analysis/README.md) describes interactive use and optional data updates.

### Atari baseline training

Use a separate Linux CUDA environment with Python 3.11.18 and an allocated GPU. The [CX3 package versions](experiments/atari-requirements.txt) were recorded after training. A clean installation remains unverified.

The example below runs Amidar with seed 0 and saves outputs in a new directory. For other runs, use the game and seed listed in the [run metadata](analysis/data/records/metadata.csv) with the [baseline configuration](PQN/purejaxql/config/alg/pqn_atari.yaml).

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

The example uses offline logging. The original experiments used W&B online.

## Repository guide

| Directory | Contents |
|---|---|
| [analysis/](analysis/README.md) | Results notebook, [input data](analysis/data/README.md), [analysis code](analysis/pqn_analysis/), generated [tables](analysis/tables/README.md) and [figures](analysis/figures/README.md). |
| [experiments/](experiments/README.md) | Coursework training scripts, [additional comparisons](experiments/extension/README.md), experiment settings and submission records. |
| [PQN/](PQN/) | Unchanged [authors’ source at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce) under the [Apache 2.0 licence](PQN/LICENSE). |

## Sources and attribution

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

The [training notes](experiments/coverage.md) list additional source revisions. The [CrossQ adaptation](experiments/extension/CROSSQ.md) includes the [MIT licence](experiments/extension/CROSSQ_LICENSE). The exploration proposal builds on [Dabney, Ostrovski and Barreto, *Temporally-Extended ε-Greedy Exploration* (ICLR 2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4).

## Acknowledgements

I used [OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI’s PDF and computer-use tools, to review the source paper and coursework brief, develop training and analysis scripts, adapt comparison methods, run local experiments, submit and monitor CX3 jobs and retries, check W&B records, generate figures and manage the repository. Codex also assisted with documentation of the experimental design and validation plan. The reported reproduction results derive from recorded runs.
