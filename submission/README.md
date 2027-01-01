# Reproducing the exploration study

The study asks whether calibrated action repetition improves the time-averaged human-normalised score (HNS) of Parallelised Q-Networks under approximately matched exploration budgets. The research contribution is the integration and calibration of stochastic action repetition, a control that independently resamples actions within exploratory sequences, and the paired duration analysis. The original PQN learner is unchanged.

## Offline reproduction

From the repository root use Python 3.11.18 and the pinned packages in [requirements.txt](../requirements.txt).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python submission/rebuild.py
```

The rebuild requires no GPU, W&B account, cluster login or additional training. Allow several minutes for plotting and input checks. Run with Python assertions enabled. It uses a temporary directory and a directory symlink on macOS or Linux. New outputs go to `submission/generated/`. The saved [figures](figures/) and [results](results/) are reference copies. The build checks the evaluation grids, run identities and policy contrasts. The PPO and PQN estimates are independently recomputed from training records. No manuscript or model weights are included.

| Report item | Source and reproduction |
|---|---|
| Exploration schematic | `timeline.py` exercises the actual sampler's decision rule on fixed inputs and renders `generated/exploration-timeline.png`. The original graphic was rasterised from a PDF, so anti-aliasing can differ. |
| Atari-10 comparison | `analysis/data/raw`, `analysis/data/records/metadata.csv` and `analysis/data/ppo_returns.log.gz` provide the histories. `analysis/pqn_analysis/atari.py` and `reproduction.py` regenerate `generated/data/figure4a.csv` and `atari10_sensitivity.csv`. See `01-atari10.png`. |
| Exploration budget and learning curves | `experiments/pilot/robustness/curves.npz` stores 75 runs. See `04-exploration-budget.png` and `02-learning.png`. Curves alone use 20-rollout bins. |
| Paired effects and duration | `03-paired-effects.png` and `05-duration.png` use the 75 main runs and 30 additional histories from `raw/duration-curves.npz`. The supplementary performance windows are in `06-performance.png`. Regenerated plots are in `generated/png`. |
| Policy and hyperparameter tables | Transcribe the decisions in `experiments/pilot/expanded/sampler.py`, the [training defaults](../PQN/purejaxql/config/alg/pqn_atari.yaml) and the recorded per-run settings in `raw/experiments.json`. These are configuration tables. |
| Compute table | `rebuild.py` prints the sum of PQN tracker runtimes and individual exploration training plus compilation times. The 99.5 GPU-hour PPO value is the previously recorded aggregate of CX3 command times. The compact PPO log includes returns only, so the aggregate is an input. All times are approximate. |
| Five-game reproduction | Compressed 400M histories in `raw/atari400/` and `raw/atari400.json` contain the 15 reported runs. The script verifies checksums and recomputes means and SDs from the last greedy evaluation. Compare `generated/data/five-games.csv` with the published scores in `analysis/data/table9_paper.csv`. |
| Policy scores and uncertainty | `generated/data/policy_means.csv` contains the three performance windows, `paired_contrasts.csv` the mean, SD, intervals and seed differences. `generated/check.txt` includes timing of first positive Freeway evaluations, realised durations, leave-one-out and final-window comparisons. |

The two NPZ inputs preserve all 1,220 logged values per field for every included run. The fields array supplies the row names. The records are metric exports, not full scheduler stdout. The original file hashes identify source histories. The analysis uses initial zero placeholders and overlapping greedy evaluations. Repetitions are paired by game and seed. Games receive equal weight within each seed, with sample SD and unadjusted post hoc t intervals over seeds. For the duration contrasts the CSV reports each alternative minus E1. Reverse the sign and swap the interval endpoints for E1 minus fixed three.

## Training and run selection

| Experiment | Seeds | Runs | Approximate single-GPU time per run |
|---|---|---:|---|
| Atari-10 PQN | 0–2 | 30 | 94 min, L40S |
| Atari-10 PPO | 0–2 | 30 | 199 min, RTX 6000 |
| Five games, 400M PQN | 0–2 | 15 | 201 min, L40S |
| Main comparison | 3–7 | 75 | 9.7 min, L40S |
| Additional duration settings | 3–7 | 30 | 11.5 min, L40S |

The Atari-10 games are Amidar, BattleZone, Bowling, DoubleDunk, Frostbite, KungFuMaster, NameThisGame, Phoenix, Qbert and Riverraid. The five-game study uses Amidar, Frostbite, Qbert, Freeway and Venture. Append `-v5` for EnvPool. For the original PQN study use the [root training instructions](../README.md#atari-baseline-training). Use 50000000 decisions for Atari-10 and 100000000 for the separate 400M run, setting both TOTAL_TIMESTEPS and TOTAL_TIMESTEPS_DECAY to that value. The 400M result is a five-game subset.

For the main comparison use the same Linux CUDA PQN installation, with the [recorded versions](../experiments/atari-requirements.txt). The following commands run one game and seed and all three policies. Use new output directories and repeat for every combination in the table. For the three extra duration settings repeat only on Freeway and Frostbite, using the existing reference E1 run.

```bash
export PQN_ROOT="$PWD/PQN"
export PYTHONPATH="$PQN_ROOT:${PYTHONPATH:-}"
out=$(mktemp -d "$PWD/pqn-run.XXXXXXXX")
game=Freeway-v5
seed=3
for mode in 0 1 4; do
  python experiments/pilot/expanded/run.py atari "$game" --mode "$mode" --seed "$seed" --rollouts 1220 --output "$out"
done
for law in mu15 mu25 fixed3; do
  python experiments/duration/duration.py "$game" "$seed" "$law" "$out"
done
```

Mode 0 is standard PQN, 1 is repetition and 4 is resampling. The reference duration law has exponent 2 and support 1–100. The extra settings use 1.5, 2.5 or exactly three decisions. See [design and original launcher history](../experiments/exploration.md) and [duration protocol](../experiments/duration/README.md). The common launcher implements the same policy rules as the initial two-game follow-up. The metadata records original script hashes.

For PPO use the [CleanRL source](https://github.com/vwxyzjn/cleanrl/tree/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb) and that revision's environment and lockfile in a separate checkout with CUDA and EnvPool. The exact original PPO environment export was unavailable. Use [the PBS script](../experiments/ppo_train.pbs) for the EnvPool XLA smoke test and training flags. From the CleanRL checkout, for example:

```bash
git checkout fe8d8a03c41a7ef5b523e2e354bd01c363e786bb
python cleanrl/ppo_atari_envpool_xla_jax.py --env-id Amidar-v5 --seed 0 --total-timesteps 50000000 --num-envs 8 --num-steps 128 --num-minibatches 4 --update-epochs 4
```

Run once per Atari-10 game and seed. The script SHA-256 starts with a6963d31e4ce. Training depends on the external GPU environment. Only the offline results build has been tested in preparing this archive.

## Scope and attribution

The data cover 180 runs. Pilots, coordination variants and other exploratory reproduction work elsewhere in this repository are excluded. The Freeway and Frostbite follow-up was selected after inspecting the main data. Five games, five seeds and short training runs limit generalisation. Freeway accounts for most of the mean gain, and the repetition versus resampling interval includes zero. Exposure matching is approximate under interruptions and schedule decay.

See [sources and licences](../README.md#sources-and-attribution) and the [AI acknowledgement](../README.md#acknowledgements). The [PQN source](../PQN/) is provided under [Apache 2.0](../PQN/LICENSE). CleanRL stays in its own external repository under its upstream terms. Published reference scores come from Gallici et al., Table 9. The remaining coursework scripts, analyses and figures document the student's study. No additional reuse licence is granted here.
