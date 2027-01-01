> Historical design retained for transparency. See the [current protocol](../experiments/exploration.md).

# Controlled exploration study

[Project overview](../README.md) · [Baseline source](../PQN/purejaxql/pqn_atari.py) · [Atari settings](../PQN/purejaxql/config/alg/pqn_atari.yaml) · [Existing runs](../analysis/data/records/metadata.csv)

**Status** — The [exploratory pilot](pilot/README.md) includes sampler tests for E0–E3 and 18 short MinAtar runs for E0–E2. All 24 [Atari trials](pilot/ATARI.md) completed across Amidar and Qbert with three seeds per policy. The six E3 trials were added separately before any Atari pilot returns were available. The full factorial study below remains a proposal.

## Hypotheses and controls

The primary prediction is that E3 improves the area under the greedy, human-normalised return curve relative to E0 at the same training budget. The proposed comparison is directional. A zero or negative paired difference would fail to support that prediction. E1 and E2 isolate the two changes. If only action counts change, the method has changed behaviour without demonstrating a learning benefit.

| Condition | Decisions when free | Action choice | Duration |
|---|---|---|---|
| E0 | Original ε-greedy | Independent uniform draws | One decision |
| E1 | Independent starts | Independent uniform draws | Truncated power law |
| E2 | Independent starts | Shuffled action blocks | One decision |
| E3 | Independent starts | Shuffled action blocks | Truncated power law |

[Dabney et al. (ICLR 2021)](https://openreview.net/pdf?id=ONBPHFZ7zG4) introduced temporally extended ε-greedy exploration. This project proposes to evaluate it in PQN together with coordination among simultaneous starts. The [Figure 15 variant](../experiments/extension/run.py) only changes the ε schedule. The [Figure 6e sweep](../experiments/extension/extra.tsv) changes parallelism. Neither implements this comparison.

**Fixed settings.** Use the same Atari wrapper, CNN, LayerNorm, RAdam (learning rate 0.00025), γ = 0.99, λ = 0.65, 128 training environments, 32-step rollouts, two epochs and 32 minibatches. Keep eight greedy evaluation environments separate. Preserve online updates without replay or a target network. Match seeds, tuning effort, hardware and evaluation frequency.

## Why equal ε can give an unfair comparison

If exploration lasts several steps, applying the baseline ε whenever a lane is free can put more of its training steps under exploration. Let a free lane start with probability p. A start occupies D decisions including the first, and a greedy choice occupies one. With constant p and no resets, the long-run exploratory share is

```text
f = p × E[D] / (1 − p + p × E[D])
p = f / (E[D] × (1 − f) + f)
```

For candidate durations 1 through 100 with probabilities proportional to d⁻², the mean is about 3.173 decisions. A 10% target share therefore needs roughly a 3.38% start probability when free. With a 10% start probability the share would instead be about 26%. A decision spans four Atari frames.

Use the original ε schedule as the target share f, annealing from 1 to 0.001 over the first 10% of training. The formula is an initial calibration for E1 and E3. Episode boundaries, life loss and changing ε can alter the realised share. Report planned and actual rates by training phase. Count an exploratory draw even if it selects the greedy action. Show non-greedy action frequency separately. Choose the calibration rule using pilot diagnostics before comparing rewards.

## When can coordination affect action selection?

Coordination applies only to environments **starting** exploration at the same parallel step. With zero or one start, independent and coordinated sampling give the same action distribution. With two or more starts, coordination can change the joint distribution. This alone establishes no effect on learning.

For E0 and E2, all 128 training environments are eligible at each step. Under independent initiation, the number of starts has a binomial distribution. The probability of at least two starts is

$$
P(n_t \geq 2) = 1 - (1-\epsilon_t)^{128} - 128\epsilon_t(1-\epsilon_t)^{127}.
$$

The [Atari schedule](../PQN/purejaxql/config/alg/pqn_atari.yaml) reaches ε = 0.001 after approximately 10% of training. During the remaining 90%, the probability is **0.748% per parallel step**, or about 75 opportunities per 10,000 steps. At ε = 0.01 it is 36.66%. These are theoretical probabilities. For E1 and E3, use the number of environments with a zero duration counter and the calibrated start probability.

**Pilot check.** Simulate E0–E3 on CPU before training. Report the fraction of steps with at least two starts separately during and after ε decay, the realised exploratory fraction and the number of distinct actions conditional on the start count. Compare E0 with E2 and E1 with E3 using identical start draws within each pair. Retain the original schedule for the main comparison. A higher ε or a larger environment count would be a separate sensitivity analysis with matched controls.

## Implementation and checks before a GPU pilot

1. **Preserve the baseline.** Keep [PQN/](../PQN) unchanged. Implement configurable sampling in a separate coursework runner. E0 must reproduce the original action stream on identical Q-values and random keys. Keep the learner and evaluation keys isolated from the extra exploration draws.
2. **Persist across rollouts.** Carry an action and remaining duration per training lane through both JAX scans. Free lanes independently decide whether to explore. A new start executes its chosen action immediately and stores D − 1. Busy lanes repeat and decrement. Clear state on the training wrapper’s done or truncation signal, including its episodic-life boundaries. Test D = 1, D = 100, a reset mid-period and a period spanning two rollouts.
3. **Balance only new starts.** With k starts and A available actions, assign independent random permutations of all A actions in full blocks and take a prefix of a fresh permutation for the remainder. Use a fixed-size mask and cumulative start ranks under JIT. Every count must be floor(k/A) or ceil(k/A). Check empty, partial and multiple blocks, uniform per-lane marginals over repeated draws and independence of starts and durations. Exclude busy and evaluation lanes.
4. **Check measurement.** Verify greedy evaluation for all conditions, unchanged loss and targets on fixed batches, finite updates and matching step grids. Compare a CPU reference with the vectorised JAX sampler. Record the start count, actual exploratory occupancy, duration and resets. When k is small, the maximum distinct count is min(k,A). Compare diversity conditional on k to avoid mistaking fewer starts for weaker coordination.

## Pilot and full experiment

**Proposed dry run.** Check all four conditions on one shared game and seed first. A candidate is Amidar, seed 0, 128 rollouts of 4,096 training decisions (524,288 steps per condition). This tests mechanics and timing only. Use the same short decay horizon for all four pilot conditions and exclude pilot scores from the main comparison. Check the late low-ε phase specifically, where simultaneous starts may be too rare to benefit from coordination.

**Full design.** Before examining variant scores, freeze the game list, calibration, duration law, coverage proxy, overhead measurement and compute limit. Use seeds 0, 1 and 2 and 50M nominal steps per game and condition if feasible. Run a fresh instrumented E0 wherever historical runs lack diagnostics. Keep the same reduced scale in every condition if necessary. At the observed 1.57 hours per baseline run, a four-condition, three-seed design costs roughly 19 GPU-hours per game before pilots, retries or extra sampler overhead. Measure actual overhead in the pilot.

**CX3 records.** Use a separate output directory for every game, condition, seed and attempt. Save resolved YAML, Git revision, training budget, package versions, GPU, timing, PBS and W&B IDs, raw metrics, model location and failure notes. Retain failed attempts. Submit only after reviewing pilot checks and resource requirements. The [existing submission scripts](launch-record.md) belong to the reproduction.

## How to analyse the results

- **Learning.** Integrate the greedy human-normalised return over a common step grid with the trapezoidal rule, dividing by the observed step span. Report final return and a final-window sensitivity check. Use a per-game score on subsets. The ten-game estimator requires all ten games.
- **Paired comparisons.** Pair by seed within game. Report E3 − E0, E1 − E0 and E2 − E0, plus the interaction (E3 − E1) − (E2 − E0). Display individual differences and their mean and sample SD. Weight games equally. With three seeds treat uncertainty as descriptive. Do not treat successive evaluations as independent trials.
- **Mechanism and coverage.** At matched start counts, compare the number of distinct actions and the variance of per-action counts. For a candidate observation-coverage proxy, count distinct downsampled, quantised frames sampled at a fixed cadence and budget. Fix the preprocessing before the study and check sensitivity to score displays. This proxy cannot identify true state visitation.
- **Overhead.** Report end-to-end time and steady-state training steps per second on matched hardware, separating compilation and logging where possible. Report negative results and deviations alongside any gains.

The main study needs one learning-curve plot with E0–E3 and uncertainty, one plot of exploration and coverage diagnostics, and a table of paired effects and runtime. These are planned outputs.
