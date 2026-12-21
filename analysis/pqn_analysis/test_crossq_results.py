"""Temporary synthetic histories test analysis gates without creating experiment data."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
import pandas as pd
import numpy as np
from .crossq_results import EXT,receipt,curves

class HistoryTests(unittest.TestCase):
    def test_completeness_and_provenance(self):
        doc=receipt()
        job=dict(line.split() for line in (EXT/'variant_jobs.tsv').read_text().splitlines())
        tasks=pd.read_csv(EXT/'variants.tsv',header=None,sep='\t')
        games={g[:-3] for g in tasks.loc[tasks[1]=='joint',2]}
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            idx=np.arange(1,12208)
            for s in [2,1,0]:
                tag='joint_Amidar-v5_'+str(s)
                path=folder/tag
                path.mkdir()
                h=path/'history.npz'
                vals=idx*0+s
                np.savez_compressed(h,env_step=idx*4096,env_frame=idx*16384,grad_steps=idx*64,
                    td_loss=vals,qvals=vals,returned_episode_returns=vals,**{'test/returned_episode_returns':vals})
                config=dict(doc['expected_settings'],NUM_ENVS=128,NUM_STEPS=32,NUM_MINIBATCHES=32,NUM_EPOCHS=2,
                            TOTAL_TIMESTEPS=50000000,TOTAL_TIMESTEPS_DECAY=50000000,TEST_ENVS=8,EPS_TEST=0.,
                            TEST_DURING_TRAINING=True,NUM_SEEDS=1,GAMMA=.99,LR=.00025,LR_LINEAR_DECAY=False,
                            MAX_GRAD_NORM=10,SEED=s,ENV_NAME='Amidar-v5',ENV_KWARGS={'frame_skip':4})
                meta=dict(config=config,tag=tag,kind='joint',pbs_id=job[tag],source_sha256=doc['expected_trainer_sha256'],
                          history_sha256=hashlib.sha256(h.read_bytes()).hexdigest())
                m=path/'run.json'
                m.write_text(json.dumps(meta))
                data=curves(games,folder)
                if s>0:self.assertFalse(data)
            self.assertEqual(list(data),['Amidar'])
            self.assertEqual(data['Amidar'].iloc[-1].tolist(),[0,1,2])
            config['CRITICS']=1
            m.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'method or configuration'):
                curves(games,folder)
            config['CRITICS']=2
            meta['source_sha256']='different-version'
            m.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'method or configuration'):
                curves(games,folder)
if __name__=='__main__':unittest.main()
