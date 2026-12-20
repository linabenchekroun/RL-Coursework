"""Run PQN using make_train, collecting the returned metrics directly on CX3."""
import hashlib, importlib, importlib.metadata, json, os, subprocess, sys, time
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np
import jax

root = Path.home()/'RL_coursework'/'PQN'
source = root/'purejaxql'
tag,family,task,seed,seeds,steps,envs,hours,gate = Path('extra.tsv').read_text().splitlines()[int(sys.argv[1])-1].split()
out = Path(sys.argv[2])
if out.name != tag or jax.default_backend() != 'gpu':
    raise RuntimeError('Tag mismatch or GPU unavailable')
seed,seeds,steps,envs = map(int,(seed,seeds,steps,envs))
module = dict(classic='pqn_gymnax',minatar='pqn_minatar',sweep='pqn_minatar',
              ppo='ppo_minatar',epsilon='pqn_atari',mlp='pqn_craftax')[family]
alg = 'pqn_cartpole' if family=='classic' else module
rev = '47af6d7b35c89ddfe633aaf7341bdb8964cb7cce'
if family=='ppo':
    # The authors removed this implementation during cleanup. Use the earlier revision.
    rev='0436c80a95e685ccc30c06a4473f9071a42d12aa'
    def historical(filename):
        return subprocess.check_output(['git','-C',str(root),'show',rev+':purejaxql/'+filename])
    code=historical('ppo_minatar.py')
    if hashlib.sha256(code).hexdigest()!='a1911e834395e5085d32f0d7f5cfd0841f838f3110fc8fc97797f1b5e439f26d':
        raise ValueError('Unexpected PPO source')
    # Preserve the metrics already computed by the PPO update instead of discarding them.
    code=code.replace(b'return runner_state, None',b'return runner_state, metrics')
    (out/'ppo_minatar.py').write_bytes(code)
    sys.path.insert(0,str(out))
    m=importlib.import_module('ppo_minatar')
    cfg=OmegaConf.to_container(OmegaConf.create(historical('config/alg/ppo_minatar.yaml').decode()))
    cfg['WANDB_LOG_DURING_TRAINING']=False
else:
    m=importlib.import_module('purejaxql.'+module)
    cfg=OmegaConf.to_container(OmegaConf.load(source/'config'/'alg'/(alg+'.yaml')))
    if int(cfg['TOTAL_TIMESTEPS_DECAY'])!=steps: raise ValueError('Decay budget mismatch')
if family=='epsilon':
    cfg.update(EPS_START=1.,EPS_FINISH=.7,EPS_DECAY=1.)
if family=='sweep':
    # Reconstructed fixed 128-sample minibatches and two passes per transition.
    length=max(32,128//envs)
    cfg.update(NUM_ENVS=envs,NUM_STEPS=length,NUM_MINIBATCHES=envs*length//128)
if int(cfg['TOTAL_TIMESTEPS'])!=steps or cfg['NUM_ENVS']!=envs: raise ValueError('Plan mismatch')
cfg.update(ENV_NAME=task,NUM_SEEDS=seeds,SEED=seed,WANDB_MODE='disabled',SAVE_PATH=None)
rng=jax.random.PRNGKey(seed)
vector=family!='epsilon'
keys=jax.random.split(rng,seeds) if vector else rng
start=time.perf_counter()
train=m.make_train(cfg)
run=jax.jit(jax.vmap(train) if vector else train)
res=jax.block_until_ready(run(keys))
seconds=time.perf_counter()-start
print('Seconds including JIT',seconds,flush=True)
hist={k.replace('test_returned_episode_returns','test/returned_episode_returns'):
      np.atleast_2d(np.asarray(v)) for k,v in res['metrics'].items()}
block=envs*cfg['NUM_STEPS']
grid=np.arange(1,steps//block+1)*block
np.testing.assert_array_equal(hist['env_step'],np.tile(grid,(seeds,1)))
for metric in ['returned_episode_returns']+([] if family=='mlp' else ['test/returned_episode_returns']):
    x=hist[metric]
    if x.shape!=(seeds,len(grid)) or not np.isfinite(x).any(axis=1).all():
        raise ValueError(metric)
    if family!='mlp' and not np.isfinite(x[:,-1]).all(): raise ValueError('Nonfinite endpoint')
    print(metric,x[:,-1])
histfile=out/'history.npz'
np.savez_compressed(histfile,**hist)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
versions={}
for p in ('jax','jaxlib','numpy','flax','optax','chex','gymnax','distrax','envpool','craftax'):
    try: versions[p]=importlib.metadata.version(p)
    except importlib.metadata.PackageNotFoundError: pass
info=dict(tag=tag,family=family,pbs_id=os.environ['PBS_JOBID'],revision=rev,config=cfg,
          keys=np.asarray(keys).tolist(),seconds_including_jit=seconds,device=jax.devices()[0].device_kind,
          versions=versions,source_sha256=sha(m.__file__),history_sha256=sha(histfile))
(out/'run.json').write_text(json.dumps(info,indent=2,default=lambda v:v.item()))
