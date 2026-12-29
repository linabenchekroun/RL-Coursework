# Combined exploration in PQN

[Study plan](PLAN.md) · [Learning curves](results/atari.pdf) · [Sensitivity and diagnostics](results/atari_checks.pdf) · [Paired differences](results/atari_paired.csv) · [Run summaries](results/atari_summary.csv)

**Question.** At a fixed training budget, does combining persistent and coordinated exploration improve PQN’s average greedy performance relative to standard ε-greedy exploration?

The pilot provides mixed evidence. The combined method improved the training average in three of six paired comparisons. It finished ahead in five of six. Performance at the end of training and performance over the whole learning process therefore lead to different conclusions.

## Design

Each game used four policies and seeds 0–2, with 4,997,120 decisions per run. E0 is standard PQN, E1 repeats exploratory actions, E2 coordinates actions across environments starting exploration together, and E3 combines both changes. Each game ran on one L40S, with the method order rotated across seeds. The 24 histories passed checks of their hashes, configurations, evaluation grids and exploration behaviour. The [submission record](RETRIES.md) identifies both successful jobs and previous failures.

The primary outcome is the trapezoidal area under the greedy human-normalised score curve divided by the observed training span. All differences below are percentage points. We subtract E0 within each game and seed before calculating the mean and sample standard deviation (SD). The learning curves use the learner’s rolling evaluations, including initial placeholder values. Successive evaluations may share episodes.

![Learning curves and seed-level differences](results/atari.png)

## Paired changes in the training average

| Game | Contrast | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---|---:|---:|---:|---:|
| Amidar | E1 − E0 | +1.14 | −1.79 | +1.37 | +0.24 ± 1.76 |
| Amidar | E2 − E0 | −0.81 | −1.41 | −2.11 | −1.44 ± 0.65 |
| Amidar | E3 − E0 | +0.73 | −0.69 | −1.19 | −0.38 ± 1.00 |
| Amidar | Interaction | +0.40 | +2.51 | −0.46 | +0.82 ± 1.53 |
| Qbert | E1 − E0 | +3.79 | −0.54 | −2.32 | +0.31 ± 3.14 |
| Qbert | E2 − E0 | +2.26 | +1.40 | −3.51 | +0.05 ± 3.11 |
| Qbert | E3 − E0 | +4.60 | +0.74 | −1.61 | +1.24 ± 3.14 |
| Qbert | Interaction | −1.44 | −0.12 | +4.22 | +0.88 ± 2.96 |

The interaction is (E3 − E1) − (E2 − E0). It asks whether coordination helps more when actions persist. Its sign varied across seeds in both games. Averaging E3 − E0 equally across the two games gives +0.43 points. Two games and three seeds provide little evidence for a general advantage.

## Does the evaluation window matter?

| E3 − E0 | Training average | Final score | Last two updates | Last 10% | Last 20% |
|---|---:|---:|---:|---:|---:|
| Amidar | −0.38 | +3.29 | +3.34 | +4.23 | +1.63 |
| Qbert | +1.24 | +2.68 | +2.61 | +0.80 | +1.59 |

The final score and last two updates were planned secondary measures. The [wider windows and leave-one-seed-out checks](results/atari_sensitivity.csv) are post hoc. Each wider window averages the last 122 or 244 logged scores. All seeds remain in the primary analysis.

- On Amidar, E3 finished ahead in all three seeds. Its advantage persisted for all three over the final 10%, but only two over the final 20%. The full-training mean favoured E0.
- On Qbert, removing seed 0 changes the training-average difference from +1.24 to −0.44. The final difference ranged from −5.41 to +12.77 across seeds.

![Paired sensitivity checks, coordination opportunities and sampled observations](results/atari_checks.png)

## What changed during exploration?

Coordination can change the sampled actions only when at least two environments initiate exploration together. For E3 this occurred on 95.6% of parallel steps during the first 10% of training and 0.068% thereafter. E2 had corresponding rates of 98.9% and 0.772%. This limits opportunities for direct coordination late in training. Earlier actions can still affect later learning.

Both coordinated methods achieved the maximum possible distinct actions among simultaneous starts. Repeated actions lasted about 3.00 decisions on Amidar and 2.89 on Qbert. E3 spent 5.04% and 4.98% of decisions exploring respectively, compared with 5.13% for E0 on both games. Exposure was close but imperfectly matched. Distinct sampled frames are sensitive to visual changes and do not establish state coverage.

| Game | E0 | E1 | E2 | E3 | Job elapsed |
|---|---:|---:|---:|---:|---:|
| Amidar | 8,610 | 8,537 | 8,626 | 8,539 | 2 h 03 min |
| Qbert | 8,552 | 8,488 | 8,564 | 8,511 | 2 h 07 min |

Values are mean training decisions per second excluding compilation. Elapsed times cover all 12 trials per game. Differences in throughput are small and may reflect machine load.

## Initial proposal and subsequent decision

Keep one primary comparison, E3 against E0, with the training average as the primary outcome. Retain E1 and E2 as exploratory evidence about the two components. This tests the combined policy as a whole. Establishing an interaction would require all four methods again.

Before collecting further results, specify the same two games, fresh paired seeds 3–7, the same budget and an equally weighted game mean. Report each game separately and retain the last 10% as a secondary measure. This proposed 20-run follow-up checks seed robustness on these games only. It would take approximately 3.5 GPU-hours at the observed rate, before queueing or retries. On 28 December we expanded this proposal to retain both component policies and submitted [40 trials with fresh seeds](followup/PLAN.md).

## Rebuild

From this directory, run `python analyse.py atari` with NumPy and Matplotlib installed. This reads the [24 saved histories and manifests](results/atari/) and writes the figures, [per-run data](results/atari_runs.csv), [phase diagnostics](results/atari_phases.csv), paired contrasts, summaries and sensitivity checks. It launches no training.
