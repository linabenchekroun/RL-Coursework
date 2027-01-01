# Exploring temporal persistence in PQN

[Overview](../README.md) · [Original PQN learner](../PQN/purejaxql/pqn_atari.py) · [Training defaults](../PQN/purejaxql/config/alg/pqn_atari.yaml) · [Analysis](pilot/robustness/README.md)

## What changed

The original Atari-10 reproduction compared PQN and PPO at approximately 200 million frames. For the contribution, E0 is the standard PQN behaviour policy retrained at the shorter study budget. The learner, network, loss and optimiser are shared. The independent variable is the rule for selecting exploratory actions. Compare E1 against E0 for the overall change, E1 against E4 for the effect of repeating the same action, and E4 against E0 for grouping alone.

### Sampling

E0 explores independently with probability ε. E1 and E4 sample D from 1 to 100 with probability proportional to D⁻². E1 repeats one uniform draw. E4 draws independently at each step, so successive actions may coincide. A sequence can cross rollout boundaries but resets on a terminal training transition or episode end. A greedy action is chosen when no sequence is active and no new sequence begins.

Let m = E[D]. At a free decision an exploratory start occupies m decisions on average and a greedy action occupies one. With a constant start probability p and uninterrupted durations, the long-run exploration fraction is pm/(1 − p + pm). Solving for a target ε gives **p = ε / [m(1 − ε) + ε]**. The time-varying schedule and interruptions make the match approximate. Measured exploratory shares were 5.14% (E0), 5.04% (E1) and 5.04% (E4), including random draws equal to the greedy action.

### Protocol

- Amidar, Qbert and Frostbite have dense rewards. Freeway and Venture have sparse rewards under [Bellemare et al.'s classification, Table 1](https://arxiv.org/pdf/1606.01868#page=15). Two sparse games cannot establish a general effect of reward density.
- Five seeds per game and arm (3–7). The original pilot seeds 0–2 stay separate. Each run used 1,220 rollouts of 128 environments × 32 decisions (19,988,480 emulator frames at frame skip 4). The shortened budget allows paired comparisons across games. Scores need not reflect eventual performance.
- ε decays linearly from 1 to 0.001 during the first 10% of training. LayerNorm, RAdam at 0.00025, γ = 0.99, λ = 0.65, gradient norm limit 10, two epochs and 32 minibatches per epoch. No per-condition tuning. One NVIDIA L40S per job on Imperial CX3.
- Each rollout logs a rolling greedy evaluation from eight separate environments. Normalise returns as 100 × (score − random)/(human − random) using the [wrapper](../PQN/purejaxql/utils/atari_wrapper.py). Retain the original initial placeholders. Integrate by trapezoids over the observed decision grid and divide by its span. Also report the last evaluation and mean over the final 122 updates.
- Pair within game and seed. Report individual differences, sample SDs and positive counts. Weight games equally. Overlapping evaluations are not independent replicates. [Exposure and sensitivity checks](pilot/robustness/README.md) include each leave-one-game-out estimate.

## Study history

The [initial plan](../archive/exploration-original.md) and [pilot](../archive/pilot/ATARI.md) examined coordination as well as persistence. The [follow-up](../archive/pilot/followup/PLAN.md) retained all four original conditions on Amidar and Qbert. After inspecting pilot results and some follow-up runs, the main question narrowed to persistence. A [redraw control](pilot/controls/README.md) and [three more games](pilot/expanded/README.md) were added. This sequence of decisions limits confirmatory claims. The [duration study](duration/README.md) is a separate exploratory analysis.

## Reproducing the study

For offline analysis run the commands in the [root README](../README.md). The compact dataset contains the metrics used by the analysis and original history hashes. For training, install the [Atari dependencies](atari-requirements.txt) and the local PQN package on Linux with CUDA. From the repository root, use a new output directory for each launch group.

```bash
export PQN_ROOT="$PWD/PQN"
export PYTHONPATH="$PQN_ROOT:$PYTHONPATH"
out=$(mktemp -d "$PWD/pqn-run.XXXXXXXX")
for mode in 0 1 4; do
  python experiments/pilot/expanded/run.py atari Freeway-v5 --mode "$mode" --seed 3 --rollouts 1220 --output "$out"
done
python experiments/pilot/expanded/compare.py "$out" Freeway-v5 3
```

This example uses the unified sampler. Original job records identify the exact code used for the [first two games](../archive/pilot/followup/jobs.csv), [their E4 runs](pilot/controls/E4-jobs.csv) and [three additional games](pilot/expanded/jobs.csv). The recorded coordination policies did not enter the 75-run summary. Timing comparisons should account for different diagnostic logging.
