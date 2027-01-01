# Figures

[Study overview](../../README.md) · [Numerical results](../results/README.md) · [Reproduction guide](../README.md)

The figures follow the order of the paper. The comparison of evaluation windows is provided as a supplementary diagnostic.

## Exploration policies

![Illustration of independent exploration, action repetition and resampling](exploration-timeline.png)

The illustration holds the number of exploratory decisions fixed. The empirical study matches the proportion approximately.

## Atari-10 reproduction

![Atari-10 performance over training and sensitivity to the evaluation protocol](01-atari10.png)

Panel (a) compares greedy PQN returns with PPO training returns. Panel (b) also compares training returns for both algorithms. The uncertainty summaries use three seeds.

## Realised exploration budgets

![Proportion of exploratory decisions over the entire run and during the initial decay](04-exploration-budget.png)

The two panels use different horizontal scales. A random draw counts as exploration even when it selects the greedy action.

## Greedy evaluation during training

![Learning curves for five Atari games and their equally weighted mean](02-learning.png)

Each plotted point averages 20 successive rollouts within each seed. The numerical analysis uses all 1,220 unbinned observations.

## Paired policy comparisons

![Paired differences in time-averaged human-normalised score](03-paired-effects.png)

Positive values favour repetition. Circles show matched seeds, and diamonds and whiskers show means and one sample standard deviation.

## Sensitivity to duration

![Duration distributions evaluated on Freeway and Frostbite](05-duration.png)

The reference distribution reuses the corresponding runs from the main comparison. The two games were chosen after inspecting the main results.

## Supplementary analysis

![Comparison of the time average, final training decile and last evaluation](06-performance.png)

The three windows summarise the same trajectories. Successive rolling evaluations can include overlapping episodes.
