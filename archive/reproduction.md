# Additional reproduction experiments

These experiments document the broader assessment of Gallici et al. The historical queue counts are snapshots. See the [reported results](../README.md) for the evidence used in the paper.

## Figure 5 · Stability and multi-agent learning

### Figure 5a · Baird’s counterexample

Across ten paired initialisations, the mean squared temporal-difference error over the final 100 transitions was **0.030 ± 0.033 with LayerNorm** and **10.19 ± 20.26 without normalisation** (mean ± sample SD). The unnormalised runs showed substantial variation. The reconstruction did not reproduce the magnitude of the loss reported in the paper.

[Diagnostics](../analysis/tables/baird.csv) · [Implementation](../experiments/baird.py)

![Squared TD error and value drift in five Baird conditions](../analysis/figures/figure7a_baird.png)

### Figure 5c · SMAX

At 9,830,400 steps, the interquartile mean win rate for PQN-VDN was **88.43%** (pointwise 95% bootstrap interval 85.40–90.82%). The [analysis](../analysis/tables/smax_iqm.csv) covers [nine maps with ten seeds each](../analysis/tables/smax_win_rates.csv), including one archived run on 2s3z. Results for QMIX, VDN and MAPPO are pending.

![PQN-VDN win rate with a bootstrap interval on nine SMAX maps](../analysis/figures/figure5c_smax.png)

The Craftax, Overcooked and Hanabi comparisons in Figures 5b, 5d and 5e remain incomplete.

## Figure 6 · PQN ablations

### Figures 6a and 6c · Normalisation and λ-returns

The [per-game results](../analysis/tables/atari_endpoints.csv) cover 30 of 60 additional normalisation runs and 27 of 90 additional λ runs. Three games have all four λ settings. Increasing λ from 0.65 to 0.9 raised the mean return on Bowling and lowered it on NameThisGame. The exploration study retains the baseline value of λ = 0.65 across games.

| Final evaluation return, mean ± sample SD | λ = 0.65 | λ = 0.9 |
|---|---:|---:|
| Bowling | 29.54 ± 1.63 | 72.38 ± 10.00 |
| NameThisGame | 17,457.50 ± 2,602.80 | 8,745.42 ± 3,383.93 |
| Qbert | 22,803.35 ± 441.15 | 23,297.95 ± 2,566.13 |

![Available normalisation comparisons across Atari-10](../analysis/figures/figure6a_partial.png)

![Four lambda values on the three Atari games with complete seed groups](../analysis/figures/figure6c_partial.png)

### Figure 6e · Parallel environments

The [MinAtar experiment](../experiments/extension/extra.tsv) varies the number of parallel environments. Results are pending. The exploration study holds this number at 128 to isolate the effect of action selection.

## Supporting measurements on CX3

### Figure 8 · Classic control

[Learning curves and elapsed times](../analysis/figures/figure8_cx3.pdf) cover ten PQN seeds per task, ten DQN seeds for Acrobot and nine for CartPole. On the L40S, PQN trained ten seeds together in 18.45 s for CartPole and 22.90 s for Acrobot. DQN averaged 203.54 s and 251.21 s per single-seed process. The [timing scopes](../analysis/tables/figure8_summary.csv) differ in seed batching and process startup, precluding a direct estimate of the paper’s speedup.

### Figure 11 · Atari Pong

All three PQN seeds reached a greedy score of at least 20. [First crossings](../analysis/tables/figure11_pong.csv) occurred at 7.61, 4.92 and 10.12 minutes, including compilation. None reached 20 within the paper’s four-minute reference. The final mean was 20.42 ± 0.80 (sample SD). [Pong curves](../analysis/figures/figure11_pong.pdf) cover PQN only. DQN Pong is pending.

## Scope and limitations

The [reproduction audit](coverage.md) documents incomplete comparisons, including the [CrossQ adaptation](../experiments/extension/CROSSQ.md), and deviations from the published methods. The Figure 15 experiments vary the ε schedule independently of the five-game persistence study.

The [figure gallery](../analysis/figures/README.md) includes individual Atari runs, SMAX maps and [classic control results](../analysis/tables/figure8_pqn.csv). [Figure 13](../analysis/figures/figure13_reference.pdf) recalculates published scores from Table 9.

<details>
<summary>Imperial CX3 job records · 23 December 2026, 10:09 UTC</summary>

The [job ledger](../analysis/tables/all_jobs.csv) records 234 completed, 246 queued and 314 held entries. Each of the [93 original retries](../analysis/data/records/retries.csv) and the [CartPole seed 6 replacement](../experiments/extension/timing_retries.tsv) counts once under its latest job ID. Some jobs contain multiple seeds. The ledger excludes local CPU runs and the archived SMAX seed.

</details>

## Reproducing the results

### Earlier notebook and pilot analysis

From the repository root, run the following commands in a fresh Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
python experiments/pilot/robustness/analyse.py
python analysis/rebuild.py
```

After installation, the pilot script regenerates the study figure and tables. The analysis script executes the notebook in a temporary directory and verifies the figures and tables against the saved outputs. It requires no GPU, cluster access or Weights & Biases (W&B) account. The [analysis guide](../analysis/README.md) describes interactive use and optional data updates.
