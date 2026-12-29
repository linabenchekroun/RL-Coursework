# Three additional Atari games

All 45 runs completed and passed validation. [Main analysis](../robustness/README.md).

Design recorded 28 December 2026 before submitting these runs, after inspecting some Amidar and Qbert results. Report the additional games separately as well as in a five-game summary. Keep seeds 0–2 out of the primary comparison.

## Question and controls

Does holding one exploratory action improve average greedy performance when exploration time is approximately matched? Compare calibrated repetition (E1) with standard PQN (E0), then with calibrated sequences of independently redrawn actions (E4). E4 minus E0 measures the effect of grouping. No additional tuning. Reuse the controls sampler, update only the permitted modes, checks, game list and launch order. E0 and E1 have the same action rules as the follow-up. Each group uses the same environment, learner, seed, GPU, rollout count and greedy evaluation policy.

[Frostbite has dense rewards, Freeway and Venture have sparse rewards in Bellemare et al.'s taxonomy (Table 1)](https://arxiv.org/pdf/1606.01868#page=15). The original Amidar and Qbert games are dense. This extends the range of tasks. Five games cannot establish a causal effect of reward sparsity.

## Execution

One L40S job per game and seed (3–7), three separate training processes per job, rotated order. Each process uses 1,220 rollouts × 128 environments × 32 decisions = 4,997,120 decisions. Each job requests 45 minutes. Fifteen jobs request up to 11.25 GPU-hours, with expected usage near 7.6 based on the earlier L40S timings. Report actual compute from PBS. Compare throughput cautiously because diagnostic logging differs from the first cohort.

The first job for each game uses seed 3. The remaining four depend on that job exiting successfully. A technical error or all three policies having no positive greedy evaluation return blocks automatic expansion on that game. The latter is a budget diagnostic only. Preserve those histories, disclose the outcome and review before retrying. A single positive return does not establish learning. Do not change the seeds based on which method wins.

CX3 working directory is ~/RL_coursework/exploration_expanded_v1. Each per-job directory holds copies of the scripts, a checksum manifest, PBS ID, results/expanded.log and results/atari. The latter contains paired.json and individual histories with metadata. To replicate in a clean directory on CX3, copy the files listed by SHA256SUMS and the manifest, then run e.g. qsub -v GAME=Freeway-v5,SEED=3 expanded.pbs. See jobs.csv for hosts and dependencies.

## Analysis

For each game and seed use the trapezoidal integral of rolling greedy human-normalised score divided by observed decision span. Keep the original initial placeholders. Report all paired differences, their mean, sample SD, sign counts and leave-one-seed-out sensitivity. Use equal game weights for complete comparisons. Show final score, mean over the last 122 updates, raw scores and trajectory of scores to identify floor effects. Compare measured exploratory share over the full run, initial 122 updates and remainder. Check average duration, resets, within-sequence action changes, proportion differing from greedy, and elapsed time. Report uncertainty across seeds rather than treating successive evaluations as independent.

The CPU smoke test uses Breakout-MinAtar, 16 rollouts, seed 17 and modes 0, 1 and 4 with separate invocations of run.py. Validate the output using python compare.py OUTPUT Breakout-MinAtar 17 --smoke. Exclude smoke results from Atari analyses.
