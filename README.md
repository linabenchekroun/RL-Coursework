# Temporally Extended Exploration in Parallelised Q-Networks under Controlled Exploration Budgets

**Lina Benchekroun** · Imperial College London · Reinforcement Learning for Bioengineers (BIOE70077)

[Reproduction guide](submission/README.md) · [Experimental protocol](experiments/exploration.md) · [Figures](submission/figures/) · [Numerical results](submission/results/) · [Research archive](archive/README.md)

Does repeating an exploratory action improve Parallelised Q-Networks (PQN) when the proportion of decisions spent exploring is held approximately constant? This study reproduces selected Atari results from [Gallici et al. (2025)](https://arxiv.org/abs/2407.04811) and separates two features of temporally extended exploration. An agent can group exploratory decisions into consecutive sequences, and it can repeat the same action throughout each sequence.

**Main finding.** Across five Atari games, action repetition improved mean time-averaged human-normalised score (HNS) by **8.57 percentage points** over standard PQN. Excluding Freeway reduced the gain to **0.91 points**. The estimated advantage of repetition over independent resampling within sequences was **2.71 points** (95% CI −1.97 to 7.39). The evidence for an additional benefit of repeating the same action remains inconclusive.

## Experimental design

The study adapts the εz-greedy policy of [Dabney et al. (2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4) to PQN. The [sampler](experiments/pilot/expanded/sampler.py) changes action selection during training. The network, optimiser and learning targets are shared across conditions. The initiation probability accounts for expected sequence length. Episode boundaries, life loss and the decaying exploration schedule make budget matching approximate.

| Training policy | Exploratory action selection | Realised exploration | Time-averaged HNS |
|---|---|---:|---:|
| Standard PQN (E0) | Draw one action independently at each exploratory decision | 5.14% | 12.00% |
| εz-greedy (E1) | Repeat one uniformly sampled action for the sampled duration | 5.04% | 20.57% |
| Resampling control (E4) | Use the same initiation and duration rules as E1, drawing a fresh action at each step | 5.04% | 17.86% |

The [protocol](experiments/exploration.md) specifies the calibration and evaluation procedure. Each policy used five matched seeds (3–7) on Amidar, Freeway, Frostbite, Q*bert and Venture, with 19,988,480 emulator frames per run. Exploration counts include random draws equal to the greedy action.

## Results

### Reproduction of published Atari results

At approximately 200 million frames, the Atari-10 estimator ranked PQN above PPO, consistent with the published ordering. Estimated median Atari-57 HNS was 174.28% for PQN and 152.97% for PPO. The gap fell from 21.32 to 2.86 percentage points when both estimates used training returns. The separate 400-million-frame comparison reports final greedy returns on five games. It does not estimate a full-suite median.

[Atari-10 comparison](submission/figures/01-atari10.png) · [Evaluation sensitivity](submission/results/atari10_sensitivity.csv) · [Five-game comparison with Table 9](submission/results/five-games.csv)

### Temporal clustering and action repetition

![Paired game-level differences in time-averaged HNS for repetition versus standard PQN and the resampling control](submission/figures/03-paired-effects.png)

*Each circle represents one matched seed. Diamonds and whiskers show the mean and one sample standard deviation. Positive differences favour action repetition.*

| Comparison | Mean difference in time-averaged HNS (percentage points) | 95% CI |
|---|---:|---:|
| Repetition − standard PQN | +8.57 | [3.08, 14.05] |
| Resampling − standard PQN | +5.86 | [−2.96, 14.67] |
| Repetition − resampling | +2.71 | [−1.97, 7.39] |

The analysis integrates each greedy evaluation curve over the observed training interval and divides by its length. Games receive equal weight within each seed. Paired *t* intervals describe variation across five seeds conditional on these games. Over the final 10% of training, resampling exceeded repetition by 3.50 points on average.

[Learning curves](submission/figures/02-learning.png) · [Exploration budgets](submission/figures/04-exploration-budget.png) · [Evaluation windows](submission/figures/06-performance.png) · [Paired differences](submission/results/paired_contrasts.csv)

### Sensitivity to exploration duration

The exploratory follow-up compared three truncated power laws and a fixed duration of three decisions. On Freeway, the reference distribution produced a mean time-averaged HNS of 61.35%, compared with 34.70% for fixed repetition. On Frostbite the corresponding scores were 16.69% and 16.42%. These games were selected after the main comparison. Changes in the power-law exponent affect both mean duration and tail behaviour.

[Duration analysis](submission/figures/05-duration.png) · [Duration protocol](experiments/duration/README.md) · [Per-run measurements](submission/results/runs.csv)

## Reproducing the results

The [180 reported runs](experiments/README.md) used approximately 215 GPU-hours on Imperial CX3. PPO runtime is an aggregate estimate. The [reproduction guide](submission/README.md) maps the figures and tables to their inputs, documents software versions and provides training commands. To regenerate the results locally, run the following commands from the repository root on macOS or Linux. Once dependencies are installed, the analysis requires neither network access nor a GPU.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python submission/rebuild.py
```

The script writes to `submission/generated/` and preserves the reference figures and tables. The [research archive](archive/README.md) documents the pilot, coordinated exploration and broader reproduction experiments. The [original notebook](analysis/PQN_Reproduction.ipynb) provides historical analyses. Use the command above for the report.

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

## Sources and attribution

The [PQN source](PQN/) is an unchanged copy of [PureJaxQL at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce), distributed under the [Apache 2.0 licence](PQN/LICENSE). The coursework contributions comprise the calibrated exploration policies, training adapters, experimental controls and paired analyses.

The Atari-10 estimator follows [Aitchison et al. (2023)](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The PPO comparison uses [CleanRL at fe8d8a0](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py). The published columns in [Table 9](analysis/data/table9_paper.csv) are from [Gallici et al., page 44](https://arxiv.org/pdf/2407.04811#page=44).

The [training notes](archive/coverage.md) list additional source revisions. The [CrossQ adaptation](experiments/extension/CROSSQ.md) includes the [MIT licence](experiments/extension/CROSSQ_LICENSE). The exploration study builds on [Dabney, Ostrovski and Barreto, *Temporally-Extended ε-Greedy Exploration* (ICLR 2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4).

## Acknowledgements

I used [OpenAI Codex](https://openai.com/codex/) in VS Code (interface label GPT-6.3 Astra), including OpenAI’s PDF and computer-use tools, to review the source paper and coursework brief, develop training and analysis scripts, adapt comparison methods, run local experiments, submit and monitor CX3 jobs and retries, check W&B records, generate figures and manage the repository. Codex also assisted with documentation of the experimental design and validation plan. The reported reproduction results derive from recorded runs.

[ChatGPT](https://chatgpt.com/) (OpenAI) assisted with literature searches, theoretical clarification, experimental design, drafting and revision. Codex also assisted with statistical analysis and the preparation and offline verification of the supplementary archive.
