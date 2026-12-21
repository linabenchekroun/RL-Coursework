# Figure 6a · CrossQ-style Atari comparison

**Status at activation, 21 December 2026 at 00:03 Dubai time.** All 30 existing jobs were still waiting. Amidar seed 0 was queued on an L40S and the other 29 were held pending its successful exit. No earlier run had produced a result. The same PBS IDs now load the updated code. [Activation record](crossq_activation.json) · [Job IDs](variant_jobs.tsv) · [Plan](variants.tsv)

The [PQN paper, Sections 3.3 and 5.5](https://arxiv.org/pdf/2407.04811#page=7) describes techniques from CrossQ but does not specify the exact Atari implementation. The [original CrossQ release](https://github.com/adityab/CrossQ/tree/a318a266679bec3f9d93c44e029860a6da077c89) is for continuous control. This is a discrete-action reconstruction. It cannot establish the authors’ exact procedure or isolate the effect of one change.

## Method

- The [authors’ critic update](https://github.com/adityab/CrossQ/blob/a318a266679bec3f9d93c44e029860a6da077c89/sbx/sac/sac.py#L311-L347) evaluates paired current and next inputs in a single batch. Our two independently initialised CNNs each receive the same joint batch. Both train on the same detached one-step target. Their half mean squared errors are summed.
- For each possible next action we take the smaller Q estimate, then choose the highest of those minima. The resulting target is `reward + 0.99 × (1 − done) × max_action min_critic Q(next_state, action)`. The terminal mask removes bootstrapping. Greedy actions follow the same rule. This is clipped double Q-learning adapted to discrete actions, with no actor, entropy bonus or target network.
- [BatchRenorm](crossq_renorm.py) comes from [the official source](https://github.com/adityab/CrossQ/blob/a318a266679bec3f9d93c44e029860a6da077c89/sbx/sac/policies.py#L37-L186) under the [MIT licence](CROSSQ_LICENSE). Momentum is 0.99 and epsilon is 0.001. Renormalisation begins after 100,000 minibatch updates. Each critic maintains separate statistics, frozen during action selection. Placement follows PQN’s four hidden normalisation sites.
- We retain PQN’s CNN widths, parallel Atari environments, RAdam, exploration schedule and 8 greedy evaluation environments. There is no replay. Compared with standard PQN, the one-step target, twin networks and normalisation all change. Each seed has 12,207 rollouts, 781,248 optimiser steps and 199,999,488 actual training frames. A twin-critic step involves more computation than a single-critic step.
- The original scheduler tag `joint` is retained for traceability. The previous single-critic implementation was backed up on CX3. A different source hash, an incorrect seed or missing evaluations exclude a result from this comparison. Figures 6a and 14 require three valid seeds for a game. The full 6a curve requires all ten games under each of the four conditions.

## Verification

Run the following from the coursework repository root. Use the PQN environment for the first command and the analysis environment for the second. Neither command submits jobs.

```bash
python experiments/extension/test_crossq.py
python -m unittest discover -s analysis -p test_crossq_results.py
```

The first test uses synthetic frames to check the full training shapes, the terminal mask and stopped target gradient, the renormalisation boundary and a compiled optimiser update. The second test uses temporary records to check seed completeness and reject incompatible methods. No synthetic records are counted in the reported results. Actual GPU completion, memory usage, wall time and scores must be checked separately.
