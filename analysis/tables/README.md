# Numerical results

[Five-game paired estimates](../../experiments/pilot/robustness/paired.csv) · [Sensitivity](../../experiments/pilot/robustness/sensitivity.csv)

[Notebook](../PQN_Reproduction.ipynb) · [Figure gallery](../figures/README.md) · [Inputs and job records](../data/README.md)

The notebook generates these CSV files. Missing scores indicate insufficient evidence. SD is the sample standard deviation across seeds. The SMAX aggregate uses a pointwise bootstrap interval.

## Results by paper panel

| Panel | Tables |
|---|---|
| Figure 4a and Table 3 | [Scores and paper values](table3_200m.csv), [matched curves](figure4a.csv), [PQN estimates](50M_steps_estimate.csv) and [evaluation sensitivity](atari10_sensitivity.csv) |
| Figures 4b–c and Table 9 | [Atari-57 measured and published scores](table9.csv). The count column gives the available seeds per game. |
| Figure 4d | [PQN runtime in hours](runtime_hours.csv). Logging overhead and GPU differences limit speed comparisons. |
| Figures 5a and 7a | [Baird stability diagnostics](baird.csv) |
| Figures 5c and 17 | [SMAX interquartile mean and interval](smax_iqm.csv) and [map summaries](smax_win_rates.csv) |
| Figures 6a, 6c and 14 | [Atari endpoints by condition](atari_endpoints.csv) and [PQN returns by budget](final_returns.csv) |
| Figure 8 | [CPU evaluation](figure8_pqn.csv) · [L40S results](figure8_summary.csv) · [Timing and greedy endpoints](figure8_seeds.csv) · [Training returns by bin](figure8_bins.csv). A PQN job’s elapsed time repeats on all ten seed rows. Count each job once for timing. |
| Figure 11 | [Pong first crossings and final scores](figure11_pong.csv) · [Full callback histories](figure11_curves.csv). Seconds start before compilation. |
| Figure 13 | [Published score ratios](figure13_reference.csv) and [Table 3 recalculation](table3_reference_check.csv). Both use published reference data. |

## Job status and validation

- [All jobs](all_jobs.csv) combines 530 original configurations and 264 additional jobs. [Original batch](tracker.csv) gives the first 530 entries alone. Use `job` for the current PBS identifier, `depends_on` for a prerequisite and `snapshot_utc` for the observation time. A held job is waiting on another job.
- [PQN audit](audit.csv), [PPO audit](ppo_audit.csv) and [additional history audit](extra_audit.csv) document run identities and checks.
- [Seed coverage](coverage.csv), [configuration variation](config_unique_counts.csv) and [software versions](versions.csv) describe the inputs and the environment used to produce these outputs.
