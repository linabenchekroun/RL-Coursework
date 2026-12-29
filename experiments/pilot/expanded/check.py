"""Validate a single control without selecting on performance."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

def require(ok, message):
    if not ok:
        raise ValueError(message)

def check(folder,game,seed,arm,smoke=False):
    root=Path(folder)/f'{game}_s{seed}_E{arm}'
    meta=json.loads((root/'run.json').read_text())
    require((meta['game'],meta['seed'],meta['mode'])==(game,seed,f'E{arm}'),'identity')
    path=root/'history.npz'
    require(hashlib.sha256(path.read_bytes()).hexdigest()==meta['history_sha256'],'history hash')
    for file in ['sampler.py','adapter.py','run.py']:
        require(hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==meta['scripts'][file],file)
    n=16 if smoke else 1220
    cfg=meta['config']
    require(cfg['TOTAL_TIMESTEPS']==cfg['TOTAL_TIMESTEPS_DECAY']==n*4096,'budget')
    with np.load(path) as z:
        grid=np.arange(1,n+1)*4096
        np.testing.assert_array_equal(z['env_step'],grid)
        np.testing.assert_array_equal(z['grad_steps'],grid//64)
        if not smoke:
            require(meta['suite']=='atari' and cfg['EPS_TEST']==0 and cfg['TEST_ENVS']==8,'evaluation')
            require(z['test/returned_episode'].sum()>0,'no evaluation episodes')
            require(np.isfinite(z['test/normalized_returned_episode_returns']).all(),'scores')
            np.testing.assert_array_equal(z['env_frame'],grid*4)
        starts=z['pilot_starts']
        busy=z['pilot_continuations']
        changes=z['pilot_changes']
        np.testing.assert_array_equal(starts+busy,z['pilot_exploratory'])
        require(((busy.sum()==0) if arm==0 else (busy.sum()>0)) and (changes<=busy).all(),'continuation counts')
        require(changes.sum()>0 if arm==4 else changes.sum()==0,'within-sequence changes')
        print(root.name,'continued',busy.sum(),'changed',changes.sum(),
              'exploratory share',z['pilot_exploratory'].sum()/grid[-1])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('game')
    p.add_argument('seed',type=int)
    p.add_argument('arm',type=int,choices=(0,1,4))
    p.add_argument('--smoke',action='store_true')
    check(**vars(p.parse_args()))
