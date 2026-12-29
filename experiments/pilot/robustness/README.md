# Action persistence in PQN

These additional checks were selected after reviewing results. Retain the five-game estimate as primary. Leaving out each game in turn assesses sensitivity, without removing unfavourable runs. Do not treat the 25 game–seed pairs as 25 independent environments.

Run python analyse.py here using NumPy and Matplotlib. The input curves.npz contains the selected rollout metrics for all 75 validated histories, their source SHA-256 values and a fields array. To rebuild it, run python extract.py in the pqn_atari environment on CX3 with the original study folders in place, redirecting stdout to a new binary file. No training is needed.

E0 is standard PQN. E1 repeats an action. E4 redraws a random action on every exploratory decision within a burst. Time spent exploring is targeted approximately. Comparing E1 and E4 controls the initiation and duration rules but resets can make realised sequences differ.

- runs.csv gives one record per game, seed and arm. The first positive value is the first logged rolling return above zero. Blanks mean none was observed. These are not timestamps for individual in-game rewards. Exposure percentages use training decisions and split at the first 122 of 1,220 rollouts.
- paired.csv gives within-seed differences, means, sample SDs and positive counts for three contrasts. Scores are percentages of the human–random gap. mean_hns is the trapezoidal time average over the full observed grid, last10_hns averages the final 122 updates and final_hns is the last logged evaluation. Evaluation values are rolling returns and can share episodes.
- sensitivity.csv gives equally weighted means over the games retained, with counts of positive game–seed differences.
- persistence.pdf and persistence.png show the primary contrasts across all seeds and a descriptive Freeway learning curve in raw reward units. The 20 disjoint bins are for display only.

Freeway shows a large performance difference. Both E0 and E1 first recorded positive average greedy returns at 262,144 decisions for every seed. The records cannot establish first reward discovery. The gain emerges in later performance. Venture has many near-zero scores, so use absolute differences and report this floor effect.
