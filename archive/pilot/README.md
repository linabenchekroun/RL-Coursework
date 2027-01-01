# PQN exploration pilot

Historical pilot. For the completed five-game comparison, see the [study protocol](../../experiments/exploration.md) and [results](../../experiments/pilot/robustness/README.md).

[Atari follow-up with seeds 3–7](followup/PLAN.md) · [CX3 job IDs](followup/jobs.csv)

**Atari** · [Findings and proposed follow-up](ATARI.md) · [Learning curves](results/atari.pdf) · [Diagnostics](results/atari_checks.pdf) · [Paired differences](results/atari_paired.csv)

## MinAtar

[Learning curves (PDF)](results/minatar.pdf) · [Paired differences](results/minatar_paired.csv) · [Run summaries](results/minatar_runs.csv) · [Exploration by phase](results/minatar_phases.csv) · [Pilot plan](PLAN.md)

**Neither method consistently improved learning across both games.** Repeating actions improved the final Asterix score in all three seeds. The advantage was smaller over the last two evaluations and almost absent when averaging over training. Coordination changed the actions selected during exploration, with mixed effects on return.

## Learning results

All 18 MinAtar runs completed on CPU. Each used 262,144 training decisions. The table gives means over seeds 0, 1 and 2 in game-specific reward units. Average return is the area under the greedy evaluation curve divided by the training span. We used the initial evaluation and eight fresh evaluations at intervals of 32,768 decisions. Each evaluation uses completed episodes from eight greedy environments over 1,000 steps per environment.

| Game | Policy | Average return | Final return | Last two evaluations | Actual exploration | Decisions per start |
|---|---|---:|---:|---:|---:|---:|
| Breakout | E0 · Original | 2.187 | 3.820 | 3.741 | 5.91% | 1.00 |
| Breakout | E1 · Repeated | 2.332 | 3.312 | 3.262 | 5.10% | 1.91 |
| Breakout | E2 · Coordinated | 2.222 | 3.296 | 3.131 | 5.91% | 1.00 |
| Asterix | E0 · Original | 0.830 | 0.883 | 0.998 | 5.91% | 1.00 |
| Asterix | E1 · Repeated | 0.834 | 1.343 | 1.161 | 6.02% | 2.96 |
| Asterix | E2 · Coordinated | 0.766 | 0.871 | 0.886 | 5.91% | 1.00 |

![Mean learning curves and individual paired differences for both games](results/minatar.png)

**Temporal persistence.** On Asterix, paired final gains were +0.379, +0.463 and +0.538. The mean gain fell from +0.460 at the endpoint to +0.163 over the last two evaluations and +0.004 across training. On Breakout, the mean change across training was +0.144 with sample SD 1.448. Two seeds improved, while the third lost 1.516. Episode boundaries interrupted many sequences, reducing actual exploration despite using the same target. This complicates attributing the differences to persistence alone.

**Coordination.** E2 matched E0's start counts at every rollout and achieved the maximum possible number of distinct actions at simultaneous starts. Its average return changed by +0.035 (sample SD 1.758) on Breakout and −0.064 (0.225) on Asterix. Mean final scores were lower on both games. The [run table](results/minatar_runs.csv) also includes distinct observations among 512 board snapshots. Similar observations can correspond to different underlying states.

**When coordination applies.** A separate [six-action simulation](results/simulated.csv) with 128 training lanes, no resets and the 1,220-rollout Atari pilot schedule found at least two simultaneous starts on 98.82% of steps during decay and 0.75% afterwards for E0 and E2. At exactly two starts after decay, mean distinct actions increased from 1.83 to 2.00 across 255 opportunities. With persistence, simultaneous starts occurred on only 0.085% of steps after decay. [Counts conditional on start frequency](results/conditional.csv) cover all four samplers. The original MinAtar learning comparison excluded E3. A short E3 software test used a separate seed and is excluded from these results.

## Interpretation and limits

These short MinAtar runs use the released MinAtar learner with an Atari-style exploration schedule. They are separate from the Atari reproduction. Uncertainty is descriptive with three paired seeds. The same seeds selected for exploration should be disclosed as pilot data if used to choose the subsequent question. Reserve fresh seeds or games for confirmation.

[Summary statistics](results/minatar_summary.csv) include throughput excluding compilation. The instrumented policies share a compiled program. Some runs overlapped with CPU checks, so timings do not isolate implementation overhead. Phase-specific durations divide occupied decisions by starts within that phase. Sequences crossing a phase boundary can contribute to both phases.

## Reproduction instructions

Run from this directory with Python 3.11 and the packages recorded in each [run manifest](results/minatar/Breakout-MinAtar_s0_E0/run.json). The default source is the unmodified [PQN checkout](../../PQN). Set `PQN_ROOT` only if it is elsewhere. The adapter checks the upstream file hash before changing the training function in memory. The JAX sampler uses additional randomness only for duration and coordination. Tests compare the E0 action stream against the released Atari function and all reported metrics and training state arrays against the released MinAtar learner over eight rollouts.

```sh
python test_sampler.py
python simulate.py
python analyse.py minatar
```

To repeat training, use a new output directory. Existing trial folders are protected from overwriting. To analyse the repeat separately, use a clean copy of this directory with the repeat as `results/minatar`.

```sh
for game in Breakout Asterix
do
    python run.py minatar "$game-MinAtar" --rollouts 64 --output repeat/minatar
done
```

**Atari attempts.** Both L40S replacements completed successfully on 27 December. The [analysis](ATARI.md) uses the 24 validated trials from jobs `336352.pbs-8` and `336353.pbs-8`. Both original RTX batches ended with a cuDNN error before saving any completed trials. The [retry record](RETRIES.md) documents the 24 L40S comparisons and the separate RTX diagnostic. Use only the L40S histories for analysis.

**Previous attempts.** The [initial Atari pilot](pilot_rtx.pbs) was submitted on CX3 in `~/RL_coursework/exploration_pilot_rtx_v1` with the [Atari environment](../../experiments/atari-requirements.txt). On 22 December 2026 at 10:02 UTC, RTX 6000 job `282767.pbs-8` replaced the unstarted [L40S submission](pilot.pbs) `282234.pbs-8`. The replacement requests one GPU for at most seven hours. It uses on-demand GPU memory allocation, as verified in the [separate compatibility check](RTX.md). The 18 comparisons cover Amidar and Qbert, seeds 0–2, and E0–E2. Each trial uses 1,220 rollouts (4,997,120 decisions). The [validation script](validate.py) checks step grids, episode completion, diagnostics and observed exposure after each matched group. The job stops on failure. W&B uploads and model exports are disabled. Raw histories, manifests and logs are stored in the job directory on CX3.

**Atari pilot extension, 22 December 2026.** The [E3 batch](pilot_e3.pbs) was submitted separately as `282803.pbs-8` at 10:06 UTC under `~/RL_coursework/exploration_e3_rtx_v1`. Its six trials use the same games, seeds, budgets, RTX 6000 model and memory setting as job `282767.pbs-8`. The walltime limit is 2 hours 45 minutes. The sampler and learner are unchanged. The runner now accepts mode 3 and checks both repetition and action diversity. The [archived runner](archive/run_v1.py) verifies the hashes of earlier histories. Timing comparisons between jobs can reflect hardware or scheduling differences.

To rebuild the comparison from the saved histories, run `python analyse.py atari`. The paired table reports the interaction (E3 − E1) − (E2 − E0) by game and seed. For learning scores, a positive value means the benefit of coordination was larger with persistence. Atari uses the upstream rolling test score on each update, including initial zero returns before completed episodes. Its normalised scores are multiplied by 100. The last two updates can contain overlapping episodes. Interpret the final window as a sensitivity check only. The shorter decay horizon precludes comparison against the historical full-budget runs.
