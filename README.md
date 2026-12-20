# Reinforcement learning coursework · PQN

Start with the [executed results notebook](analysis/Atari10_Results_Analysis.ipynb). The [experiment ledger](analysis/tables/tracker.csv) records one row per planned configuration. The [figures](analysis/figures) and [tables](analysis/tables) are generated from the local data. No training or sign-in is needed to read the results.

## Reproduction checkpoint

At 17:08 UTC on 20 December 2026, CX3 showed 275 queued jobs, 92 jobs held on success dependencies and no jobs running. Of the 530 configurations, 163 had finished. The historical 2s3z SMAX run is additional. The first attempt failed for 93 Atari configurations. All have a retry receipt, including the queued Amidar diagnostic. A receipt confirms submission only.

| Comparison | Measured | Published | Evidence |
|---|---:|---:|---|
| PQN, Atari-10 estimate at 200M frames | 174.28 ± 17.10 | 191 | [Table 3 comparison](analysis/tables/table3_200m.csv) |
| PPO, Atari-10 estimate at 200M frames | 152.97 ± 26.88 | 165 | [Matched histories](analysis/tables/figure4a.csv) |
| PQN, Amidar return at 400M frames | 1,603.42 | 1,408.15 | [Table 9 comparison](analysis/tables/table9.csv) |

The first two rows show the mean and sample standard deviation over three seeds at the last complete rollout. PQN reports greedy evaluation while PPO reports returns from training. See the notebook for aggregation and limitations. The reproduction does not establish a new contribution. An independent research question and controlled comparison remain separate coursework work.

![Atari-10 comparison](analysis/figures/50M_steps_estimate.png)

## Regenerate the analysis

Use Python 3.11.18 and the versions in [requirements.txt](requirements.txt). From the repository root, install the analysis dependencies in a dedicated environment and select that interpreter for the notebook in VS Code or Jupyter.

```bash
python -m pip install -r requirements.txt
```

On the original Mac the existing rl_analysis environment already contains these packages. Restart the kernel and run all cells in analysis/Atari10_Results_Analysis.ipynb from the analysis directory. The default run uses the included histories, checks the identity, step grid and endpoint of each series, then writes PNG and PDF plots and CSV tables. No external account is needed for the cached analysis. The notebook uses analysis.py for the original Atari calculations and report.py for the cross-experiment comparisons. A missing seed prevents a full-suite claim.

Optional update from the live projects, from the repository root with the analysis environment active:

```bash
python analysis/refresh.py --cx3-user YOUR_IMPERIAL_USERNAME
```

This command reads scheduler records and project metrics. It never submits jobs. It needs Imperial connectivity, an existing trusted SSH host key, and an authorised W&B login for the project in histories.py. Omit the username option for W&B only. Re-run the notebook afterwards. The dated PBS snapshot is the fallback when no newer scheduler report is available. PBS may expire old jobs. Check the remote logs before retrying anything marked unconfirmed. Running this command is optional and separate from the offline analysis.

## Code, configurations and data

- [PQN](PQN/) is a complete unmodified source snapshot of [mttga/purejaxql at 47af6d7](https://github.com/mttga/purejaxql/tree/47af6d7b35c89ddfe633aaf7341bdb8964cb7cce), distributed under the [Apache 2.0 licence](PQN/LICENSE). The upstream tree is tracked directly so a regular clone includes it. No second repository or submodule is required.
- [Gallici et al., Simplifying Deep Temporal Difference Learning, ICLR 2025](https://arxiv.org/pdf/2407.04811) provides the reference experiments. The published values in data/table9_paper.csv under analysis come from page 44. The Atari-10 estimator uses [Aitchison et al., 2023](https://proceedings.mlr.press/v202/aitchison23a/aitchison23a.pdf). The [CleanRL PPO source](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari_envpool_xla_jax.py) is external.
- The added analysis, experiment tracking, PBS wrappers and comparison plots are separate from inherited code. See [experiment notes](experiments/README.md), [the 440-row plan](experiments/plan.tsv), [baseline config](PQN/purejaxql/config/alg/pqn_atari.yaml) and [actual baseline metadata](analysis/tables/metadata.csv).
- The per-update data are in analysis/data/raw and analysis/data/series. analysis/data/ppo_returns.log.gz contains identity and return lines from the 30 PPO logs. The other CSV files identify runs and published comparators. These are metric exports, not full console archives. Original logs, Hydra configs and models remain on Imperial CX3. Model weights, secrets and the coursework paper are excluded.
- Before submission, collect the full run logs and training environment versions for every reported experiment, document the independent contribution and exact rerun commands, and verify access to any external data. The paper and README need the full AI and collaboration disclosures. Record the matching release in the paper and keep the manuscript out of the public repository until marking is over.

## AI assistance record for review

OpenAI Codex in VS Code ([OpenAI](https://openai.com/codex/), interface identified as GPT-6.3 Astra) assisted with code, reading the brief and literature, organising the repository, querying W&B and Imperial PBS, submitting the diagnostic and dependent jobs, validating histories, producing plots and drafting notes. OpenAI computer-use tooling in Codex interacted with the VS Code terminal. These records are subject to author verification. Add any other tools or collaboration used before submission. Experimental quantities come from logged data and published comparators are labelled separately.
