# Atari pilot retries on 27 December 2026

Both 22 December L40S submissions failed during CUDA initialisation on `cx3-20-5` before completing a trial. CX3 accepted the following replacements at 13:50 UTC on 27 December. The new directories are under `~/RL_coursework/exploration_retry_v3/`. The commands in each directory's `submission.txt` override the script's walltime and select a specific host. The four policies and three seeds per game are unchanged.

| Game | PBS ID | L40S host | Limit | Directory |
|---|---|---|---|---|
| Amidar | 336352.pbs-8 | cx3-20-4 | 3 h | amidar |
| Qbert | 336353.pbs-8 | cx3-20-6 | 3 h | qbert |

Both jobs exited successfully on 27 December. The [analysis](ATARI.md) includes all 24 histories, verified against the recorded checksums and validation criteria. The submission record below describes the earlier attempts.

# Atari pilot retries on 22 December 2026

CX3 accepted the following jobs at 12:21 UTC. Each directory is relative to `~/RL_coursework/exploration_retry_v2/`. The previous RTX jobs `282767.pbs-8` and `282803.pbs-8` both stopped on their first trial with `CUDNN_STATUS_INTERNAL_ERROR` on `cx3-11-4`. They produced no completed histories. The short compatibility check had passed on `cx3-11-7`. These observations alone do not establish the cause of the failures.

| PBS ID | Directory | Hardware request | Trials | Limit |
|---|---|---|---|---|
| 283655.pbs-8 | rtx_diagnostic | RTX 6000 on cx3-11-7 | Amidar E0, seed 0 | 45 min |
| 283656.pbs-8 | amidar | L40S | Amidar E0–E3, seeds 0–2 | 3 h |
| 283657.pbs-8 | qbert | L40S | Qbert E0–E3, seeds 0–2 | 3 h |

On 23 December 2026 at 18:40 UTC, we reduced the walltime for both queued L40S jobs from four hours to three hours using `qalter -l walltime=03:00:00` for each job ID. PBS confirmed that both jobs retained their original queue entry times and all other resource requests. The submission script records the original four-hour limit.

The [RTX diagnostic](diagnostic_rtx.pbs) uses the [original pilot runner](archive/run_v1.py) as `run.py` to repeat the first failed baseline at the full pilot budget. Its history is stored separately under `results/diagnostic`. A successful test on this host cannot establish that all RTX nodes are compatible. The allocation can use a different GPU on the same host.

The two [L40S jobs](pilot_l40s.pbs) use the [four-policy runner](run.py), [validation code](validate.py), [adapter](adapter.py) and [sampler](sampler.py) in separate clean directories. Both use the same settings as the earlier pilot. Each game runs all four methods on one GPU, rotating the order by seed. Each run comprises 1,220 rollouts of 4,096 training decisions (4,997,120 decisions, 19,988,480 frames). The jobs request PBS mail on abort or end. A message that a job ended does not establish that it passed validation.

After both jobs succeed, verify `results/pilot.log` and all 12 histories per game. Combine only the two L40S `results/atari` directories into the local pilot's `results/atari` and run `python analyse.py atari`. Exclude diagnostic and earlier attempts. Retain failed logs for troubleshooting.

## Submission record

The commands below document the existing jobs. Repeating them would request additional GPU time. Each was run from its own working directory with the corresponding source files above.

```sh
# rtx_diagnostic
qsub -N PQDiag11x7 diagnostic_rtx.pbs
# amidar
qsub -N PQFullAmid -v GAME=Amidar-v5 pilot_l40s.pbs
# qbert
qsub -N PQFullQber -v GAME=Qbert-v5 pilot_l40s.pbs
```
