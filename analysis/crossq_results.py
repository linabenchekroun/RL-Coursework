"""Only accept the activated discrete CrossQ adaptation for Figures 6a and 14."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

EXT=Path(__file__).resolve().parents[1]/'experiments'/'extension'
LABEL='CrossQ-style'


def receipt():
    doc=json.loads((EXT/'crossq_activation.json').read_text())
    for filename,checksum in doc['files'].items():
        if hashlib.sha256((EXT/filename).read_bytes()).hexdigest()!=checksum:
            raise ValueError('Figure 6a deployed file mismatch: '+filename)
    return doc


def validate(row,info,history):
    doc=receipt()
    cfg=info['config']
    expected=dict(doc['expected_settings'],NUM_ENVS=128,NUM_STEPS=32,NUM_MINIBATCHES=32,
                  NUM_EPOCHS=2,TOTAL_TIMESTEPS=50000000,TOTAL_TIMESTEPS_DECAY=50000000,
                  TEST_ENVS=8,EPS_TEST=0.,TEST_DURING_TRAINING=True,NUM_SEEDS=1,GAMMA=.99,
                  LR=.00025,LR_LINEAR_DECAY=False,MAX_GRAD_NORM=10)
    if (info.get('kind')!='joint' or info.get('source_sha256')!=doc['expected_trainer_sha256']
        or row.job not in doc['preflight'] or any(cfg.get(k)!=v for k,v in expected.items())):
        raise ValueError('Unrecognised Figure 6a method or configuration for '+row.tag)
    if cfg['ENV_KWARGS']['frame_skip']!=4:
        raise ValueError('Unexpected frame skip')
    updates=np.arange(1,12208)
    for key,stride in [('env_frame',16384),('env_step',4096),('grad_steps',64)]:
        np.testing.assert_array_equal(history[key],updates*stride)
    for key in ('test/returned_episode_returns','returned_episode_returns','td_loss','qvals'):
        x=history[key]
        if x.shape!=updates.shape or not np.isfinite(x).all():
            raise ValueError('Invalid Figure 6a metric '+key)


def curves(games,folder=Path('data/extension')):
    from collect import audit
    jobs=pd.read_csv(EXT/'variant_jobs.tsv',sep='\t',names=['tag','job'])
    grid=pd.read_csv(EXT/'variants.tsv',sep='\t',names='tag family task seed steps hours gate'.split())
    rows=grid.query("family=='joint'").merge(jobs,on='tag',validate='one_to_one').assign(seeds=1)
    expected={(g+'-v5',i) for g in games for i in range(3)}
    if (len(rows)!=30 or set(zip(rows.task,rows.seed))!=expected
        or set(rows.job)!=set(receipt()['preflight'])):
        raise ValueError('Figure 6a receipt or seed grid mismatch')
    valid={}
    for row in rows.itertuples():
        path=folder/row.tag
        if not path.exists():continue
        audit(path,row)
        with np.load(path/'history.npz',allow_pickle=False) as h:
            valid.setdefault(row.task[:-3],{})[row.seed]=pd.Series(
                h['test/returned_episode_returns'],index=pd.Index(h['env_frame'],name='env_frame'))
    print('CrossQ-style adaptation ·',sum(map(len,valid.values())),'of 30 validated histories')
    return {g:pd.DataFrame(v).sort_index(axis=1) for g,v in valid.items() if set(v)=={0,1,2}}
