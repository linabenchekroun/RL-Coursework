"""Reject invalid Atari groups without selecting on scores."""
import hashlib,json,sys
import numpy as np
from pathlib import Path

def validate(folder,game,seed,n,combined=False):
    saved=[]
    for method in ([3] if combined else range(3)):
        root=Path(folder)/f'{game}_s{seed}_E{method}'
        meta=json.loads((root/'run.json').read_text())
        assert (meta['game'], meta['seed'], meta['mode']) == (game,seed,'E'+str(method))
        assert meta['config']['TOTAL_TIMESTEPS']==meta['config']['TOTAL_TIMESTEPS_DECAY']==n*4096
        path=root/'history.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['history_sha256']
        assert meta['config']['EPS_TEST']==0 and meta['config']['TEST_ENVS']==8
        with np.load(path) as z:
            v={k:z[k] for k in z.files}
        np.testing.assert_array_equal(v['env_step'],4096*np.arange(1,n+1))
        assert v['test/returned_episode'].sum()>0, 'no completed evaluation episodes'
        assert v['pilot_obs'].shape==(n,8,16,21)
        assert v['pilot_multi'][:int(.1*n)].sum()>0
        occ=v['pilot_exploratory'].sum()/(4096*n)
        target=v['pilot_target'].sum()/(n*32)
        print(root, 'target',target,'observed',occ,'late multi',v['pilot_multi'][int(np.ceil(.1*n)):].mean()/32)
        assert abs(occ-target)<.015, 'exploration deviates by over 1.5 percentage points'
        if method in (1,3): assert v['pilot_exploratory'].sum()>v['pilot_starts'].sum()
        if method in (2,3):
            np.testing.assert_array_equal(v['pilot_distinct'],v['pilot_possible'])
        saved.append(v)
    if combined:
        print('E3 persistence and coordination checks passed')
        return
    for field in ('starts','multi','pairs','possible','target','exploratory'):
        np.testing.assert_array_equal(saved[0]['pilot_'+field],saved[2]['pilot_'+field])
    assert saved[0]['pilot_collisions'].sum()>=saved[2]['pilot_collisions'].sum()
    print('Group checks passed')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('game')
    parser.add_argument('seed',type=int)
    parser.add_argument('n',type=int)
    parser.add_argument('--combined',action='store_true')
    validate(**vars(parser.parse_args()))
