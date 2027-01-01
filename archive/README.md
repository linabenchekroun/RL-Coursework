# Research archive

[Reported study](../README.md) · [Run inventory](../experiments/README.md) · [Reproduction guide](../submission/README.md)

This archive preserves the development of the research question and the evidence behind design decisions. The historical launch records describe the state of the campaign when they were written. The report counts completed training runs from the recorded histories.

## Exploratory studies

| Record | Role in the study |
|---|---|
| [Initial design](exploration-original.md) | Proposed a factorial comparison of temporal persistence and coordination across environments. |
| [MinAtar pilot](pilot/README.md) and [Atari pilot](pilot/ATARI.md) | Evaluated preliminary policies. The Atari pilot used seeds 0–2 on Amidar and Q*bert and informed the subsequent controls. |
| [Pilot data](pilot/results/) | Preserves individual histories and summaries, including coordinated exploration (E2) and the combined policy (E3). |
| [Follow-up design](pilot/followup/PLAN.md) | Documents the transition to seeds 3–7. The eligible E0 and E1 runs on the first two games enter the main comparison. E2 and E3 are excluded. |

## Additional reproduction work

The [additional results](reproduction.md) summarise investigations beyond the selected Atari comparisons. The [coverage audit](coverage.md) distinguishes reproduced panels from partial or missing comparisons. The [original training plan](launch-record.md) records batch configurations, dependencies and retries.

The [historical notebook](../analysis/PQN_Reproduction.ipynb), [source logs](../analysis/data/) and [additional implementations](../experiments/extension/README.md) retain their original paths because the analysis imports them directly. The [report figures](../submission/figures/) and [numerical results](../submission/results/) are the reference outputs for the paper.
