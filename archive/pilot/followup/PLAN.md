# Atari follow-up with fresh seeds

28 December 2026. This plan replaces the two-policy proposal in the pilot analysis. It was written after reviewing seeds 0–2 and before submitting seeds 3–7. The aim is to compare all four strategies without selecting a winner from the pilot.

Use Amidar-v5 and Qbert-v5, each with seeds 3–7 and policies E0 (original PQN), E1 (repetition), E2 (coordination) and E3 (combined). Each trial has 1,220 rollouts of 4,096 decisions, giving 4,997,120 decisions. Keep the pilot's exploration schedule, validation, rotating method order, evaluation and hardware model. Each PBS job covers one game and one seed on a single L40S. The ten jobs have one-hour limits. Estimated total runtime is seven GPU-hours based on the pilot.

## Analysis specified before submission

- Use only fresh seeds for the primary comparison. Compute the trapezoidal integral of the rolling greedy human-normalised score over training decisions divided by the observed step span. Compare E1, E2 and E3 with E0 within each seed and game. Report all differences, their mean and sample SD, and the number of positive differences. Give each game equal weight in the overall mean. Report the interaction (E3 − E1) − (E2 − E0) separately.
- Compare final score and the mean over the last 122 updates as secondary outcomes. Report exploratory occupancy, effective duration, simultaneous starts, action diversity, sampled observations and throughput. Use paired seeds as the unit of comparison. Rolling evaluations overlap.
- Describe the highest average gain and its consistency across both games and individual seeds. A result that reverses between games or after removing one seed is sensitive to the sample. Do not claim a general winner from these two games. Keep pilot results separate. Label any pooled eight-seed summary exploratory.
- Require all 40 validated histories for the complete comparison. Record missing runs and retain failed attempts. Do not replace seeds based on performance.

## Submission record

All ten [jobs](jobs.csv) were queued at 08:14 UTC on 28 December 2026. The state column records that snapshot. On CX3, each directory is under `~/RL_coursework/exploration_fresh_v1/` and contains its submission command and PBS ID. The [batch script](fresh.pbs) uses the four existing [pilot scripts](../../../experiments/pilot) identified by [SHA-256 checksums](hashes.json). Results are written to each job’s own `results/atari/` directory. The original analysis script expects seeds 0–2. Analyse these new runs separately with seeds 3–7.
