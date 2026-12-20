# PQN figure gallery

[Notebook](../Atari10_Results_Analysis.ipynb) · [Experiment status](../../README.md) · [Results tables](../tables/)

The main paper’s comparisons are the priority. See the [coverage notes](../../experiments/coverage.md) for assumptions and missing controls. Every plot has a full-resolution PDF.

## Figure 5a · Baird’s counterexample

**Reconstructed experiment.** Five conditions, ten keys per condition. Squared TD error and drift from the known zero value are shown in 100-transition blocks. The loss scale differs from the paper. [PDF](figure7a_baird.pdf)

![Baird stability diagnostics](figure7a_baird.png)

## Figure 5c · SMAX

**Preliminary.** The same five seed indices on each of nine maps give a balanced PQN-VDN estimate. The band resamples seeds within each map. The other algorithms are still pending. [PDF](figure5c_smax_partial.pdf)

![SMAX preliminary win rate](figure5c_smax_partial.png)

## 1. Atari-10 · PQN and PPO

**Complete · Figure 4a.** Higher is better. The shaded bands show one sample standard deviation over three seeds. At the last common frame the scores were 174.28 for PQN and 152.97 for PPO. PQN uses greedy evaluation and PPO uses the training policy. [PDF](50M_steps_estimate.pdf)

![PQN and PPO learning curves](50M_steps_estimate.png)

## 2. Atari-10 · per-game returns

**Partial · Figure 14.** All ten games have PQN and PPO results. BatchNorm appears for seven games. The [CrossQ-style adaptation](../../experiments/extension/CROSSQ.md) appears only after three validated seeds per game. Each game uses its own vertical scale. [PDF](figure14.pdf)

![Episode returns by game](figure14.png)

## 3. Atari normalisation

**Partial · Figure 6a.** PQN denotes LayerNorm. Each game has one additional condition. A missing line means that its run group is incomplete. The full comparison requires all four settings. [PDF](figure6a_partial.pdf)

![Normalisation by game](figure6a_partial.png)

## 4. How far ahead should the learning target look?

**Partial · Figure 6c.** λ controls the weight given to longer returns. The PQN line uses λ = 0.65. At the final rollout λ = 0.9 beat that baseline on Bowling but fell below it on NameThisGame. All four settings are available on only three games. [PDF](figure6c_partial.pdf)

![Four lambda settings for Bowling, NameThisGame and Qbert](figure6c_partial.png)

## 5. SMAX · win rates

**Partial · Figure 17.** Thin lines are seeds and dark lines are means over the available seeds. The labels show coverage out of ten. Results include the archived 2s3z seed. [PDF](figure17_smax.pdf)

![Win rates across nine SMAX maps](figure17_smax.png)

## 6. PQN at 200M frames · mean and spread

**Complete.** Each game has three seeds. [PDF](50M_steps_mean.pdf)

![PQN means at 50M steps](50M_steps_mean.png)

## 7. PQN at 200M frames · individual seeds

**Complete.** Separate seed traces show the variability behind the averages. [PDF](50M_steps_seeds.pdf)

![Individual PQN runs at 50M steps](50M_steps_seeds.png)

## 8. PQN at 400M frames · mean and spread

**Partial.** Amidar is the only game with three complete seeds. The longer budget uses an independent training schedule. [PDF](100M_steps_mean.pdf)

![Amidar mean at 100M steps](100M_steps_mean.png)

## 9. PQN at 400M frames · individual seeds

**Partial.** The three Amidar returns end at 1,856.63, 1,697.50 and 1,256.13. Bowling has a single result in [Table 9](../tables/table9.csv), so it is excluded from this three-seed panel. [PDF](100M_steps_seeds.pdf)

![Amidar seeds at 100M steps](100M_steps_seeds.png)

## Supporting evidence · classic control

CPU runs measure learning. Separate GPU measurements are required for timing. [PDF](figure8_pqn.pdf)

![PQN on CartPole and Acrobot](figure8_pqn.png)

## Supporting evidence · published Atari data

Figure 13 rebuilt from published Table 9. The vertical scale gives the proportional change from Rainbow after human normalisation. [PDF](figure13_reference.pdf)

![Published score ratios](figure13_reference.png)
