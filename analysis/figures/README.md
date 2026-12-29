# Figure gallery

[Five-game study figure](../../experiments/pilot/robustness/persistence.pdf) · [Interpretation](../../experiments/exploration.md)

[Overview](../../README.md) · [Notebook](../PQN_Reproduction.ipynb) · [Tables](../tables/README.md) · [Panel coverage](../../experiments/coverage.md)

The main panels follow the paper’s numbering. Each preview links to a PDF for print and a CSV with the underlying curve or endpoint statistics. Missing panels are explained in the coverage notes.

## Main paper

### Figure 4a · Atari-10 performance

**Complete.** Higher is better. The shaded bands show one sample standard deviation over three seeds. At the last common frame the scores were 174.28 for PQN and 152.97 for PPO. PQN uses greedy evaluation and PPO uses the training policy. [PDF](50M_steps_estimate.pdf) · [Data](../tables/figure4a.csv)

![PQN and PPO learning curves](50M_steps_estimate.png)

### Figure 5a · Baird’s counterexample

**Reconstructed experiment.** Five conditions, ten keys per condition. Squared TD error and drift from the known zero value are shown in 100-transition blocks. The loss scale differs from the paper. [PDF](figure7a_baird.pdf) · [Data](../tables/baird.csv)

![Baird stability diagnostics](figure7a_baird.png)

### Figure 5c · SMAX win rate

**PQN-VDN complete.** The win-rate IQM reached 88.43% at the last fresh evaluation. The shaded band shows a pointwise 95% bootstrap interval across ten seeds within each of nine maps. QMIX, VDN and MAPPO are pending. [PDF](figure5c_smax.pdf) · [Data](../tables/smax_iqm.csv)

![PQN-VDN win-rate IQM over 90 SMAX map and seed combinations](figure5c_smax.png)

### Figure 6a · Atari normalisation

**Partial.** PQN denotes LayerNorm. Each game has one additional condition. A missing line means that its run group is incomplete. The full comparison requires all four settings. [PDF](figure6a_partial.pdf) · [Data](../tables/atari_endpoints.csv)

![Normalisation by game](figure6a_partial.png)

### Figure 6c · Return parameter λ

**Partial.** λ controls the weight given to longer returns. The PQN line uses λ = 0.65. At the final rollout λ = 0.9 beat that baseline on Bowling but fell below it on NameThisGame. All four settings are available on only three games. [PDF](figure6c_partial.pdf) · [Data](../tables/atari_endpoints.csv)

![Four lambda settings for Bowling, NameThisGame and Qbert](figure6c_partial.png)

## Appendix checks

### Figure 8 · Classic control

**CX3.** PQN runs ten seeds per batch and DQN runs one seed per process. The return curves show the available seeds and exclude the initial incomplete episode window. Process timing and seed batching differ. [PDF](figure8_cx3.pdf) · [Summary](../tables/figure8_summary.csv) · [Per-seed bins](../tables/figure8_bins.csv)

![PQN and DQN learning and timing on CartPole and Acrobot](figure8_cx3.png)

**Local CPU measurements.** The following curves show greedy PQN evaluation in a separate experiment. [PDF](figure8_pqn.pdf) · [Data](../tables/figure8_pqn.csv)

![PQN on CartPole and Acrobot](figure8_pqn.png)

### Figure 11 · Atari Pong

**Partial.** All three PQN seeds reached 20. First greedy crossings ranged from 4.92 to 10.12 minutes. The separate DQN comparison is pending. [PDF](figure11_pong.pdf) · [Thresholds and endpoints](../tables/figure11_pong.csv) · [All recorded updates](../tables/figure11_curves.csv)

![PQN Pong learning curves over time and frames, with first crossings for each seed](figure11_pong.png)

### Figure 13 · Published Atari data

Figure 13 rebuilt from published Table 9. The vertical scale gives the proportional change from Rainbow after human normalisation. [PDF](figure13_reference.pdf) · [Data](../tables/figure13_reference.csv)

![Published score ratios](figure13_reference.png)

### Figure 14 · Atari returns by game

**Partial.** All ten games have PQN and PPO results. BatchNorm appears for seven games. The [CrossQ-style adaptation](../../experiments/extension/CROSSQ.md) appears only after three validated seeds per game. Each game uses its own vertical scale. [PDF](figure14.pdf) · [Data](../tables/atari_endpoints.csv)

![Episode returns by game](figure14.png)

### Figure 17 · SMAX by map

**PQN-VDN.** Each dark line averages ten seeds. Thin lines show individual runs. The 2s3z panel includes archived seed 0. [PDF](figure17_smax.pdf) · [Data](../tables/smax_win_rates.csv)

![Win rates across nine SMAX maps](figure17_smax.png)

## Additional Atari seed plots

Atari uses four frames per environment step. Filenames use steps, so 50M and 100M correspond to 200M and 400M frames.

### 200M frames · Mean and spread

**Complete.** Each game has three seeds. [PDF](50M_steps_mean.pdf) · [Data](../tables/final_returns.csv)

![PQN means at 50M steps](50M_steps_mean.png)

### 200M frames · Individual seeds

**Complete.** Separate seed traces show the variability behind the averages. [PDF](50M_steps_seeds.pdf) · [Data](../tables/final_returns.csv)

![Individual PQN runs at 50M steps](50M_steps_seeds.png)

### 400M frames · Mean and spread

**Partial.** Amidar is the only game with three complete seeds. The longer budget uses an independent training schedule. [PDF](100M_steps_mean.pdf) · [Data](../tables/table9.csv)

![Amidar mean at 100M steps](100M_steps_mean.png)

### 400M frames · Individual seeds

**Partial.** The three Amidar returns end at 1,856.63, 1,697.50 and 1,256.13. Bowling has a single result in [Table 9](../tables/table9.csv), so it is excluded from this three-seed panel. [PDF](100M_steps_seeds.pdf) · [Data](../tables/table9.csv)

![Amidar seeds at 100M steps](100M_steps_seeds.png)
