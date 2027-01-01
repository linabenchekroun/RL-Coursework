# Numerical results

[Study overview](../../README.md) · [Figures](../figures/README.md) · [Methods and regeneration](../README.md)

## Reproduction

- [Atari-10 estimates](atari10_sensitivity.csv) give the estimated median human-normalised score across Atari-57 by policy, evaluation window and seed.
- [Five-game results](five-games.csv) compare final greedy returns with published raw scores. [Individual records](verified-runs.csv) identify the 15 runs at approximately 400 million frames.

## Exploration

- [Run summaries](runs.csv) cover 75 main runs and 30 additional duration runs. Filter by the `main` field to isolate the primary comparison.
- [Policy means](policy_means.csv) report the three performance windows and realised exploration fractions as percentages. E0 denotes standard PQN, E1 repetition and E4 resampling.
- [Paired contrasts](paired_contrasts.csv) report the difference in the order named, with individual seed differences and two-sided 95% intervals. Duration contrasts subtract the reference score from the alternative score.
- [Measurements](measurements.csv) and [diagnostics](diagnostics.csv) provide the inputs for paired analyses and the timing of the first positive logged evaluation. The latter can differ from the first reward encountered during training.
- [Statistical checks](check.txt) include comparisons by game and sensitivity to the exclusion of individual games.

The primary outcome is the area under the greedy evaluation curve divided by the observed training span. For aggregate comparisons, the analysis first averages across games within each seed. The five seed differences form the basis for each paired interval.
