# Experiments reported in the paper

[Study overview](../README.md) · [Training and analysis instructions](../submission/README.md) · [Study protocol](exploration.md)

The report draws on 75 reproduction runs and 105 exploration runs. A run is one training trajectory for a game, policy and random seed. Counts exclude evaluation episodes and reuse of the reference policy in the duration analysis.

| Experiment | Design | Seeds | Frames per run | Runs | GPU |
|---|---|---|---:|---:|---|
| Atari-10 comparison | 10 games × PQN and PPO | 0–2 | ≈200M | 60 | L40S (PQN), RTX 6000 (PPO) |
| Atari-57 subset | 5 games × PQN | 0–2 | ≈400M | 15 | L40S |
| Main comparison | 5 games × E0, E1 and E4 | 3–7 | ≈20M | 75 | L40S |
| Duration analysis | 2 games × 3 additional duration laws | 3–7 | ≈20M | 30 | L40S |
| **Total** | | | | **180** | |

## Reproduction

The [PQN configuration](../PQN/purejaxql/config/alg/pqn_atari.yaml) and [PPO launcher](ppo_train.pbs) specify the baseline implementations. The [Atari-10 logs](../analysis/data/README.md) support both the comparison of algorithms and the sensitivity analysis using training returns. The [400M histories](../submission/raw/atari400/) and [run configurations](../submission/raw/atari400.json) cover the five games used for the exploration study.

## Exploration

The [training adapter](pilot/expanded/adapter.py) integrates the [sampler](pilot/expanded/sampler.py) with the unchanged PQN learner. The [main comparison](pilot/robustness/README.md) uses matched seeds across policies. The [duration analysis](duration/README.md) reuses the ten reference runs on Freeway and Frostbite. The [configuration records](../submission/raw/experiments.json) and [per-run table](../submission/results/runs.csv) identify each condition.

The [historical archive](../archive/README.md) preserves the original pilot and the wider training campaign. The [training environment](atari-requirements.txt) differs from the [offline analysis environment](../requirements.txt).
