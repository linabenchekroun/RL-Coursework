"""Rebuild the coursework results locally, without training or network access."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw"
OUT = HERE / "generated"
DATA = OUT / "data"
MAIN = ROOT / "experiments/pilot/robustness/curves.npz"
GAMES = ["Amidar", "Frostbite", "Qbert", "Freeway", "Venture"]
if not __debug__:
    raise RuntimeError("Run Python without -O to enable validation")
os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, str(ROOT / "analysis"))


def atari10():
    """Run the two independent implementations against all 60 histories."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "data").symlink_to(ROOT / "analysis/data", target_is_directory=True)
        os.chdir(work)
        from pqn_analysis import atari, reproduction
        meta = pd.read_csv("data/records/metadata.csv")
        audit, _, curves = atari.audit(meta[meta.TOTAL_TIMESTEPS == 50000000].copy())
        assert len(curves) == 30
        atari.plot(curves)
        reproduction.independent_check(audit)
        for name in ["atari10_sensitivity", "figure4a", "ppo_audit", "audit"]:
            shutil.copyfile(work / "tables" / (name+".csv"), DATA / (name+".csv"))
        os.chdir(ROOT)
    print("Atari-10: 30 PQN and 30 PPO runs")
    return audit.loc[audit.issues == "", "runtime_s"].sum()/3600


def atari400():
    records = json.loads((RAW / "atari400.json").read_text())
    refs = json.loads((RAW / "reference.json").read_text())
    steps = np.arange(4096, 100000001, 4096)
    assert len(records) == 15
    for key, row in records.items():
        src = RAW / "atari400" / (key + ".csv.gz")
        assert hashlib.sha256(gzip.decompress(src.read_bytes())).hexdigest() == row["history_sha256"]
        t = pd.read_csv(src)
        name = row["game"] + "-v5"
        assert t.run_id.eq(key).all() and t.game.eq(name).all() and t.seed.eq(row["seed"]).all()
        assert row["config"]["ENV_NAME"] == name and row["config"]["SEED"] == row["seed"]
        np.testing.assert_array_equal(t.env_step, steps)
        np.testing.assert_array_equal(t.env_frame, 4*steps)
        y = t["test/returned_episode_returns"]
        a, b = refs[name]
        assert np.isfinite(y).all()
        np.testing.assert_allclose((y-a)/(b-a), t["test/normalized_returned_episode_returns"], atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(y.iloc[-1], row["last_greedy_return"])
        row["last_greedy_return"] = y.iloc[-1]
    v = pd.DataFrame(records.values()).drop(columns="config")
    v.to_csv(DATA / "verified-runs.csv", index=False)
    table = v.pivot(index="game", columns="seed", values="last_greedy_return").loc[GAMES,[0,1,2]]
    assert table.notna().all().all()
    paper = pd.read_csv(ROOT / "analysis/data/table9_paper.csv").set_index("game").loc[GAMES,"pqn_paper"]
    result = table.add_prefix("seed_").assign(mean=table.mean(axis=1), sample_sd=table.std(axis=1), published=paper)
    result.to_csv(DATA / "five-games.csv")
    print("400M frames: 15 verified runs")
    return v.runtime_seconds.sum()/3600


def exploration():
    runs = json.loads((RAW / "experiments.json").read_text())
    rows, diagnostics = [], []
    with np.load(MAIN, allow_pickle=False) as base, np.load(RAW / "duration-curves.npz", allow_pickle=False) as follow:
        np.testing.assert_array_equal(base["fields"], follow["fields"])
        for name, rec in runs.items():
            arm = name.split("_")[-1]
            main = arm in ("E0","E1","E4")
            if main:
                assert base[name+"_hash"].item() == rec["history_sha256"]
            h = (base if main else follow)[name]
            assert h.shape == (10,1220) and np.isfinite(h).all()
            np.testing.assert_array_equal(h[0], np.arange(1,1221)*4096)
            cfg = rec["config"]
            assert name == f'{rec["game"]}_s{rec["seed"]}_{arm}'
            assert cfg["ENV_NAME"] == rec["game"] and cfg["TOTAL_TIMESTEPS"] == 4997120
            assert rec["seed"] in range(3,8) and rec["device"] == "NVIDIA L40S"
            score = 100*h[1]
            starts = h[6].sum()
            item = dict(game=rec["game"].removesuffix("-v5"), seed=rec["seed"], policy=arm,
                        mean_hns=((score[1:]+score[:-1])/2).mean(), final_hns=score[-1],
                        last10_hns=score[-122:].mean(), exposure=h[4].mean()*100/4096,
                        early_exposure=h[4,:122].mean()*100/4096, realised_duration=h[4].sum()/starts,
                        drawn_duration=h[8].sum()/starts, cut_pct=100*h[7].sum()/starts,
                        training_seconds=rec["seconds"],compile_seconds=rec["compile_seconds"],main=main)
            rows.append(item)
            if main:
                positive = np.flatnonzero(h[2]>0)
                diagnostics.append(dict(**item,arm=arm,exploratory_pct=item["exposure"],early_pct=item["early_exposure"],
                    non_greedy_pct=h[5].mean()*100/4096,first_positive_eval_decision=h[0,positive[0]] if len(positive) else np.nan))
    df = pd.DataFrame(rows)
    assert len(diagnostics) == 75 and len(df)==105 and not df.duplicated(["game","seed","policy"]).any()
    df.to_csv(DATA / "runs.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(DATA / "diagnostics.csv",index=False)
    hours = (df.training_seconds+df.compile_seconds).groupby(df.main).sum()/3600
    print("Exploration: 75 main and 30 additional duration runs")
    return hours[True], hours[False]


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    pqn = atari10()
    subset = atari400()
    main, extra = exploration()
    # The PPO timing is a recorded aggregate. The compact log only stores returns.
    gpu = [pqn, 99.50, subset, main, extra]
    print("GPU-hours (PQN, PPO estimate, 400M, main, duration):", [round(float(h), 2) for h in gpu])
    print(f"Approximate total: {sum(gpu):.1f} GPU-hours")
    shutil.copyfile(MAIN, DATA/"main-curves.npz")
    shutil.copyfile(RAW/"duration-curves.npz", DATA/"duration-curves.npz")
    for script in ["paired_analysis.py","check.py","figures.py","timeline.py"]:
        folder = DATA if script=="paired_analysis.py" else OUT
        path = HERE/script
        if script!="timeline.py":
            path = Path(shutil.copyfile(path, folder/script))
        with (OUT/(script[:-3]+".txt")).open("w") as output:
            subprocess.run([sys.executable,str(path)],cwd=folder,stdout=output,check=True)
    print("Verified 180 runs. See submission/generated for tables, checks and figures.")
