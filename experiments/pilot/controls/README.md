# Additional exploration controls

All ten E4 jobs completed and passed validation. The submission details below record the original launch.

Submitted E4 only on 28 December 2026 at 14:24 UTC. [Ten job receipts](E4-jobs.csv). Qbert seed 3 (346398) must exit successfully, including validation, before PBS releases the other nine. E5 remains optional and unsubmitted. Each E4 job requests one L40S for at most 30 minutes. Report actual walltime separately from the five GPU-hour ceiling. The submission overrides the generic host selection to match the follow-up nodes. The original pilot and follow-up files remain unchanged. These controls were specified after inspecting pilot returns and at least one follow-up seed. Report them as additional comparisons.

| Arm | Probability of starting when free | During a sequence | Comparison |
|---|---|---|---|
| E0 (existing) | ε | One decision | Standard PQN |
| E1 (existing) | Calibrated | Hold one uniform action | Main change from E0 |
| E4 (priority) | Calibrated | Draw uniformly at each decision | E1 minus E4 tests holding one action versus grouping random decisions |
| E5 (optional) | ε | Hold one uniform action | E1 minus E5 estimates the effect of calibration |

Calibrated starts use ε / [3.172739… × (1−ε) + ε]. E1, E4 and E5 use durations 1–100 weighted by inverse squared length. E4 uses each step's existing independent random candidate. Consecutive draws can coincide. Counters persist across rollouts and reset on done or returned episode. Different trajectories can change when resets occur. Matching start rules does not guarantee equal realised exposure.

## Validation and staging

The local adapter, runner and sampler are isolated derivatives of the three files pinned in [the original script manifest](../../../archive/pilot/followup/hashes.json). The runner requires explicit mode and seed. The adapter resolves PQN from this subdirectory or PQN_ROOT. The sampler adds two controls and counts changes during continuations. Each result records the exact script hashes.

Run from this directory in the PQN environment with the upstream PQN folder on PYTHONPATH.

```bash
python test_controls.py
for arm in 4 5; do
  python run.py minatar Breakout-MinAtar --rollouts 16 --seed 17 --mode "$arm" --output smoke
  python check.py smoke Breakout-MinAtar 17 "$arm" --smoke
done
python prepare.py stage_E4 --arm 4
python prepare.py stage_E5 --arm 5
```

Preparation creates ten separate job folders per arm, verifies file checksums and prints commands without executing them. Use a new destination. Each command assumes the corresponding staging directory as the working directory. Before submission on CX3 check the remaining allocation and eligible L40S hosts, excluding the previously problematic cx3-20-5. The generic PBS template does not pin a host. Each run requests one L40S for 30 minutes. Ten runs per arm reserve up to five GPU-hours each arm. Estimate about 1.7 GPU-hours per arm from the first follow-up job, with possible additional startup costs. Validate one Atari run before scaling up. Do not combine E4 and E5 in the same job directory.

## Coursework comparison

The main comparison is E1 minus E0. E1 minus E4 tests holding the action within a sequence. E4 minus E0 tests grouping exploratory decisions. Use the same five seeds per game, unchanged learning settings, no additional tuning, and the same eight greedy evaluation environments. Report realised exposure differences and uncertainty. E4 was added after the pilot and partial follow-up results. Keep the earlier four-arm plan and disclose this amendment. Limit claims to the two games and the shortened interaction budget.

## Analysis

Pair each game and seed (Amidar and Qbert, seeds 3–7) with the corresponding E1 history. Verify matching learner source, settings, evaluation schedule, software, seed and budget. Record any hardware or timing differences. Each run has 1,220 rollouts or 4,997,120 decisions. Use the follow-up's trapezoidal training-average greedy HNS. Report all five paired differences per game, mean, sample SD and sign count. Report actual exploratory fraction during the first 122 and remaining 1,098 rollouts, non-greedy fraction, effective duration, cuts and throughput. Show final HNS separately. Analyse controls separately from E0 versus E1. Keep failures and avoid selecting seeds by score.

Local validation passed three tests, PBS syntax, checksum staging and two 65,536-decision Breakout-MinAtar CPU smoke runs. E4 changed action on 1,754 of 2,555 continuation decisions and E5 on 0 of 3,075. These are implementation tests only. The subsequent GPU runs passed the runtime checks.
