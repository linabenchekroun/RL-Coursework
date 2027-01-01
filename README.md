# Temporally extended exploration in Parallelised Q-Networks

Imperial College London · Reinforcement Learning for Bioengineers (BIOE70077)

[Study design](experiments/exploration.md) · [Results notebook](analysis/PQN_Reproduction.ipynb) · [Paired estimates](experiments/pilot/robustness/paired.csv) · [Duration study](experiments/duration/README.md) · [Reproduction audit](experiments/coverage.md)

## Coursework submission

[Reproduction guide](submission/README.md) · [Report figures](submission/figures/) · [Numerical results](submission/results/) · [Analysis scripts and run exports](submission/)

The coursework reproduces selected Atari results from *Simplifying Deep Temporal Difference Learning* and tests whether temporal persistence improves PQN under approximately matched exploration budgets. The report covers 180 runs on Imperial CX3 (approximately 215 GPU-hours). These comprise 60 Atari-10 runs, 15 PQN runs at 400 million frames, 75 exploration runs and 30 additional duration runs. PPO compute is an estimate from an aggregate timing record.

To regenerate the reported results and check the run histories, run these commands from the repository root in a fresh Python 3.11 environment. The analysis runs offline after package installation.

```bash
python -m pip install -r requirements.txt
python submission/rebuild.py
```

The mean time-averaged human-normalised score increased by 8.57 percentage points with repetition versus standard PQN (paired 95% interval 3.08 to 14.05). The difference versus resampling was 2.71 points (−1.97 to 7.39). These intervals describe variation across five matched seeds for the selected games.

## Research question

Does repeating an exploratory action improve PQN's learning performance when the policies target the same proportion of exploratory decisions?

[Gallici et al. (2025)](https://arxiv.org/abs/2407.04811) identified exploration as a limitation of PQN on Atari. This study adapts [Dabney et al.'s εz-greedy policy](https://arxiv.org/abs/2006.01782) to the original PQN learner. The design separates the effect of repeating an action from the effect of grouping exploratory decisions in time.

| Policy | Selection during exploration |
|---|---|
| E0 · Standard PQN | Sample a uniform action for one decision. |
| E1 · Repeat | Retain a uniform action for a sampled duration. |
| E4 · Redraw | Use the same duration law as E1 and sample a fresh uniform action at every decision. |

## Five-game results

All **75 runs** passed validation on Imperial CX3. Each game used five paired seeds (3–7), 4,997,120 training decisions per policy and seed, and eight greedy evaluation environments. The table reports time-averaged human-normalised scores. Differences are in percentage points and SD refers to the five paired differences.

| Game | Standard | Repeat | Redraw | Repeat − standard, mean ± SD |
|---|---:|---:|---:|---:|
| Amidar | 8.45 | 9.57 | 8.09 | +1.12 ± 2.43 |
| Qbert | 14.84 | 15.14 | 16.69 | +0.29 ± 1.78 |
| Frostbite | 14.31 | 16.69 | 23.40 | +2.38 ± 9.19 |
| Freeway | 22.16 | 61.35 | 40.79 | +39.20 ± 20.34 |
| Venture | 0.25 | 0.10 | 0.33 | −0.15 ± 0.24 |
| Equal-game mean | 12.00 | 20.57 | 17.86 | +8.57 |

![Paired effects of repeating actions and Freeway learning curves](experiments/pilot/robustness/persistence.png)

**Freeway drives most of the mean improvement.** E1 exceeded E0 in 14 of 25 pairs and E4 in 13. Excluding Freeway reduces E1's mean advantage over E0 to 0.91 points and reverses its comparison with E4 from +2.71 to −1.75 points. All methods scored close to zero on Venture. The evidence for repetition depends on the game.

[Figure PDF](experiments/pilot/robustness/persistence.pdf) · [75 run summaries](experiments/pilot/robustness/runs.csv) · [Sensitivity analysis](experiments/pilot/robustness/sensitivity.csv) · [Methods and data](experiments/pilot/robustness/README.md)

The [duration follow-up](experiments/duration/README.md) compares two additional power laws and a fixed duration on Freeway and Frostbite. All [30 additional runs](submission/results/runs.csv) are complete. Replacing the reference duration distribution with a fixed duration of three decisions reduced the mean time-averaged score from 61.35 to 34.70 on Freeway and from 16.69 to 16.42 on Frostbite. These two games were selected after reviewing the five-game results. The [original pilot](experiments/pilot/ATARI.md) included coordinated exploration and a combined policy. Those exploratory conditions are outside the main comparison.

## Source paper reproduction

The sections below also document exploratory work outside the report. The notebook, gallery and job ledger are earlier snapshots. Use the [submission guide](submission/README.md) for the complete reported sample. The [figure gallery](analysis/figures/README.md) and [coverage audit](experiments/coverage.md) distinguish completed panels from partial results.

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

At 400 million frames, the [reported subset](submission/results/five-games.csv) contains three verified runs for each of five games. The [earlier four-run table](analysis/tables/table9.csv) predates completion of this subset. There is no full-suite median. At 200 million frames, the 30 PQN runs averaged [1.57 hours per run](analysis/tables/runtime_hours.csv) on a single NVIDIA L40S on Imperial CX3, including logging. The DQN timing comparison remains incomplete.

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

## Supporting measurements on CX3

### Figure 8 · Classic control

[Learning curves and elapsed times](analysis/figures/figure8_cx3.pdf) cover ten PQN seeds per task, ten DQN seeds for Acrobot and nine for CartPole. On the L40S, PQN trained ten seeds together in 18.45 s for CartPole and 22.90 s for Acrobot. DQN averaged 203.54 s and 251.21 s per single-seed process. The [timing scopes](analysis/tables/figure8_summary.csv) differ in seed batching and process startup, precluding a direct estimate of the paper’s speedup.

### Figure 11 · Atari Pong

All three PQN seeds reached a greedy score of at least 20. [First crossings](analysis/tables/figure11_pong.csv) occurred at 7.61, 4.92 and 10.12 minutes, including compilation. None reached 20 within the paper’s four-minute reference. The final mean was 20.42 ± 0.80 (sample SD). [Pong curves](analysis/figures/figure11_pong.pdf) cover PQN only. DQN Pong is pending.

## Scope and limitations

The [reproduction audit](experiments/coverage.md) documents incomplete comparisons, including the [CrossQ adaptation](experiments/extension/CROSSQ.md), and deviations from the published methods. The Figure 15 experiments vary the ε schedule independently of the five-game persistence study.

The [figure gallery](analysis/figures/README.md) includes individual Atari runs, SMAX maps and [classic control results](analysis/tables/figure8_pqn.csv). [Figure 13](analysis/figures/figure13_reference.pdf) recalculates published scores from Table 9.

<details>
<summary>Imperial CX3 job records · 23 December 2026, 10:09 UTC</summary>

The [job ledger](analysis/tables/all_jobs.csv) records 234 completed, 246 queued and 314 held entries. Each of the [93 original retries](analysis/data/records/retries.csv) and the [CartPole seed 6 replacement](experiments/extension/timing_retries.tsv) counts once under its latest job ID. Some jobs contain multiple seeds. The ledger excludes local CPU runs and the archived SMAX seed.

</details>

## Reproducing the results

### Earlier notebook and pilot analysis

From the repository root, run the following commands in a fresh Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python experiments/pilot/robustness/analyse.py
python analysis/rebuild.py
```

After installation, the pilot script regenerates the study figure and tables. The analysis script executes the notebook in a temporary directory and verifies the figures and tables against the saved outputs. It requires no GPU, cluster access or Weights & Biases (W&B) account. The [analysis guide](analysis/README.md) describes interactive use and optional data updates.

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

The [training notes](experiments/coverage.md) list additional source revisions. The [CrossQ adaptation](experiments/extension/CROSSQ.md) includes the [MIT licence](experiments/extension/CROSSQ_LICENSE). The exploration study builds on [Dabney, Ostrovski and Barreto, *Temporally-Extended ε-Greedy Exploration* (ICLR 2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4).

## Acknowledgements

I used [OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI’s PDF and computer-use tools, to review the source paper and coursework brief, develop training and analysis scripts, adapt comparison methods, run local experiments, submit and monitor CX3 jobs and retries, check W&B records, generate figures and manage the repository. Codex also assisted with documentation of the experimental design and validation plan. The reported reproduction results derive from recorded runs.

[ChatGPT](https://chatgpt.com/) (OpenAI) assisted with literature searches, theoretical clarification, experimental design, drafting and revision. Codex also assisted with statistical analysis and the preparation and offline verification of the supplementary archive.
