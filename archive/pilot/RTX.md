# RTX 6000 compatibility check

CX3 accepted [this script](rtx.pbs) as job `282340.pbs-8` at 09:16 UTC on 22 December 2026. The working directory is `~/RL_coursework/exploration_rtx_check_v1`. The job has a 25-minute limit on one GPU.

The compatibility check passed on a Quadro RTX 6000 in 8 minutes 34 seconds. All three histories matched their recorded checksums. On-demand allocation succeeded on the first attempt. The separate [18-trial RTX pilot](pilot_rtx.pbs) `282767.pbs-8` replaced the queued L40S job `282234.pbs-8` on 22 December 2026.

The check uses the same runner, adapter, sampler and validation code as the L40S pilot. It runs original PQN, temporal persistence and coordinated exploration on Amidar, seed 0, for 128 rollouts each. Each trial comprises 524,288 training decisions. The scheduler may leave the job queued before the time limit starts.

The first attempt uses on-demand allocation of GPU memory. Only a cuDNN internal error triggers a second attempt with GPU autotuning disabled within the same job limit. Check the exit status, device and final message in `results/pilot.log`, then verify that the corresponding `standard.log` or `no_autotune.log` reports successful group checks. A failure before that point leaves later methods untested.

These runs test hardware compatibility only. Exclude their scores and timings from the 18 learning comparisons. The script cannot launch any additional jobs.
