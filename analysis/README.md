# Reproduction notebook and source data

The notebook records earlier investigations of the source paper. For the complete analysis of the 180 runs reported in the coursework, use the [reproduction guide](../submission/README.md). The final analysis reads the original Atari logs from this directory.

[Overview](../README.md) · [Notebook](PQN_Reproduction.ipynb) · [Inputs](data/README.md) · [Figures](figures/README.md) · [Tables](tables/README.md)

The [exploration study](../experiments/exploration.md) compares E0, E1 and E4 on five games and uses standard PQN as the baseline. The [pilot](../archive/pilot/README.md) is analysed separately.

The single notebook reads the saved measurements and compares them with the published results. It starts with the five-game comparison, then presents reproduction checks, follows the main paper figures and finishes with supporting analyses. The training jobs are separate.

## Run offline

From the repository root, create a Python 3.11 environment. These commands use a macOS or Linux shell.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/rebuild.py
```

[rebuild.py](rebuild.py) starts a fresh kernel, clears saved cell outputs in a temporary copy and rebuilds the results using the recorded inputs. It checks the list of outputs, numeric tables, PNG pixels and PDF signatures. Machine-specific version details and modification times are excluded from numerical comparison. Font or rendering differences across platforms can affect pixels.

To explore the results in Jupyter or VS Code, open [PQN_Reproduction.ipynb](PQN_Reproduction.ipynb), select this environment and choose **Restart Kernel and Run All**. Use the repository root or the analysis folder as your working directory. The cells write to [figures/](figures) and [tables/](tables). To save a fresh executed notebook and its outputs from the command line, use `python analysis/rebuild.py --write`.

## Where calculations happen

| Module | Responsibility |
|---|---|
| [atari.py](pqn_analysis/atari.py) | Check histories and budgets, align PQN and PPO frames, calculate scores and export curves. |
| [report.py](pqn_analysis/report.py) | Match submissions to runs and aggregate Atari, SMAX and Craftax results. |
| [reproduction.py](pqn_analysis/reproduction.py) | Combine job records, analyse Baird and classic control, and independently check Atari estimates and published references. |
| [timing.py](pqn_analysis/timing.py) | Compute classic-control learning curves and elapsed times, and first logged Pong scores of at least 20. |
| [crossq_results.py](pqn_analysis/crossq_results.py) | Validate the [CrossQ-style adaptation](../experiments/extension/CROSSQ.md) and require complete seed groups. |
| [histories.py](pqn_analysis/histories.py), [sync.py](pqn_analysis/sync.py), [curves.py](pqn_analysis/curves.py) | Read baseline metadata, retrieve W&B metrics on request and check history completeness. |

## Optional refresh for the original account

The following commands change local input data. They require access to the original W&B projects and Imperial CX3. No jobs are submitted. Run them from the repository root only when updating the snapshot.

```bash
python analysis/refresh.py --cx3-user YOUR_IMPERIAL_USERNAME
python analysis/collect.py YOUR_IMPERIAL_USERNAME
python analysis/rebuild.py --write
python analysis/rebuild.py
```

[refresh.py](refresh.py) updates the original runs. Omit the username option for W&B only. A local `data/records/pbs_latest.csv` takes precedence over the committed [snapshot](data/records/cx3_live.csv). Check missing jobs against training logs because PBS history expires.

[collect.py](collect.py) copies completed additional runs into `data/extension/<tag>/` and checks job IDs and metrics. The tracker recognises validated results. The collector reads the separate CartPole retry path recorded in [timing_retries.tsv](../experiments/extension/timing_retries.tsv) and verifies its replacement job ID. Rebuild after collection to include the new seed. New comparisons may need their own aggregation and plotting code. Review the ledger, coverage notes and written conclusions before publishing a new snapshot.
