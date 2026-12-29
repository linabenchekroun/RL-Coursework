"""Run one registered E1 duration law per process. The learner is unchanged."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'pilot' / 'expanded'
if SOURCE.is_dir():
    sys.path.insert(0, str(SOURCE))
import sampler

LAWS = {'mu15': 1.5, 'mu25': 2.5, 'fixed3': None}

def configure(law):
    exponent = LAWS[law]
    d = np.arange(1, 101, dtype=float)
    w = (d == 3).astype(float) if exponent is None else d ** -exponent
    sampler.PROB = w / w.sum()
    sampler.MU = float(sampler.PROB @ d)
    sampler.CDF = np.cumsum(sampler.PROB)
    sampler.CDF[-1] = 1.
    return dict(law=law, exponent=exponent, mean=sampler.MU,
                support=[3] if exponent is None else [1,100],
                start_rule='eps / (mean * (1 - eps) + eps)',
                driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('game',choices=['Freeway-v5','Frostbite-v5','Breakout-MinAtar'])
    p.add_argument('seed',type=int,choices=range(3,8))
    p.add_argument('law',choices=LAWS)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    cfg = configure(a.law)
    from run import train_game
    from check import check
    smoke = a.game == 'Breakout-MinAtar'
    folder = a.output / a.law
    train_game('minatar' if smoke else 'atari', a.game, [a.seed],
               16 if smoke else 1220, folder, only=1)
    path = folder / f'{a.game}_s{a.seed}_E1'
    (path/'duration.json').write_text(json.dumps(cfg,indent=2))
    check(folder,a.game,a.seed,1,smoke)
    with np.load(path/'history.npz') as h:
        starts = h['pilot_starts'].sum()
        durations = h['pilot_duration_sum'].sum()
        if a.law=='fixed3':
            np.testing.assert_array_equal(h['pilot_duration_sum'],3*h['pilot_starts'])
        else:
            sd = np.sqrt(sampler.PROB @ (sampler.D - cfg['mean'])**2)
            if abs(durations/starts-cfg['mean']) > 7*sd/np.sqrt(starts):
                raise ValueError('sampled duration outside diagnostic tolerance')
        print(cfg, 'sampled', durations/starts, 'realised', h['pilot_exploratory'].sum()/starts)
