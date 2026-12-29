"""Run on CX3 in pqn_atari, redirect standard output to curves.npz."""
import sys
from io import BytesIO
from pathlib import Path
import json,hashlib
base=Path.home()/'RL_coursework'
ds={f.read_text().strip():f.parent for b in ('exploration_fresh_v1','exploration_controls_v1/E4','exploration_expanded_v1') for f in (base/b).glob('*/pbs_id')}
import numpy as np
out={}
seen={}
fields = ['env_step','test/normalized_returned_episode_returns','test/returned_episode_returns',
          'returned_episode_returns','pilot_exploratory','pilot_different','pilot_starts',
          'pilot_cuts','pilot_duration_sum','test/returned_episode']
for d in ds.values():
 p=d/'results'
 if not any('Stopped with exit code 0 ' in f.read_text(errors='replace') for f in p.glob('*.log')): continue
 for f in p.glob('atari/*/run.json'):
  m=json.loads(f.read_text())
  if m['mode'] not in ['E0','E1','E4']: continue
  h=f.parent/'history.npz'
  assert hashlib.sha256(h.read_bytes()).hexdigest()==m['history_sha256']
  with np.load(h) as z:
   x=z['env_step'].astype(float)
   np.testing.assert_array_equal(x,np.arange(1,1221)*4096)
   y=z['test/normalized_returned_episode_returns'].astype(float)*100
   assert np.isfinite(y).all()

   group=(m['game'],m['seed'])
   pair=[m[k] for k in ['config','rng_key','source_sha256','device','versions']]
   assert pair==seen.setdefault(group,pair)
   key='%s_s%s_%s'%(m['game'],m['seed'],m['mode'])
   assert key not in out
   out[key]=np.stack([z[k].astype(float) for k in fields])
   assert np.isfinite(out[key]).all()
   out[key+'_hash']=np.array(m['history_sha256'])
assert len(seen)==25 and len(out)==150
buf=BytesIO()
np.savez_compressed(buf,fields=fields,**out)
sys.stdout.buffer.write(buf.getvalue())
