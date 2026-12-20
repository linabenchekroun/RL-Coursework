"""Run Figure 5 tasks. Import and shape checks do not step an environment or train."""
import sys,os,time,hashlib,importlib,copy,json
from pathlib import Path
sys.path.insert(0,str(Path('vendor').resolve()))
import numpy as np
import jax
from omegaconf import OmegaConf
specs=json.loads(Path('sources.json').read_text())

def setup(row):
    tag,alg,task,seed,nseeds,budget,_,_=row
    spec=specs[alg]
    path=Path('vendor')/alg
    for suffix,check in [('.py','adapted_sha256'),('.yaml','config_sha256')]:
        if check in spec and hashlib.sha256(path.with_suffix(suffix).read_bytes()).hexdigest()!=spec[check]:
            raise ValueError('Source or config mismatch '+alg)
    m=importlib.import_module(alg)
    if alg=='craft_ppo':
        c=m.defaults()
        c.update(DEBUG=False,USE_WANDB=False,SAVE_POLICY=False)
    else:
        c=OmegaConf.to_container(OmegaConf.load(path.with_suffix('.yaml')))
        c.update(WANDB_MODE='disabled',SAVE_PATH=None,NUM_SEEDS=1)
        if alg.startswith('smax'):c['MAP_NAME']=task
        if alg.startswith('cook'):c['ENV_KWARGS']['layout']=task
        if alg.startswith('hanabi'):c['ENV_KWARGS']['num_agents']=2
    c['SEED']=int(seed)
    if c['TOTAL_TIMESTEPS']!=int(budget):raise ValueError('Budget mismatch')
    snapshot=copy.deepcopy(c)
    if hasattr(m,'env_from_config'):
        env,_=m.env_from_config(copy.deepcopy(c))
        train=m.make_train(c,env)
    else:
        if alg=='cook_ippo':c['ENV_KWARGS']['layout']=m.overcooked_layouts[task]
        train=m.make_train(c)
    def action(key):
        result=train(key)
        return result['metric']['returned_episode_returns'] if alg=='craft_ppo' else result['metrics']
    return snapshot,action

def run(row,check):
    tag,alg,task,first,nseeds,budget,_,_=row
    conf,action=setup(row)
    block=conf['NUM_STEPS']*conf['NUM_ENVS']
    updates=int(budget)//block
    if check:
        shape=jax.eval_shape(action,jax.random.PRNGKey(0))
        print(alg,shape,flush=True)
        if shape.shape!=(updates,):raise ValueError('Metric shape')
        return
    out=Path('results')/tag
    if jax.default_backend()!='gpu':raise RuntimeError('GPU required')
    compile_run=jax.jit(action)
    times=[]
    for seed in range(int(first),int(first)+int(nseeds)):
        key=jax.random.split(jax.random.PRNGKey(seed),1)[0]
        start=time.perf_counter()
        values=np.asarray(jax.block_until_ready(compile_run(key)))
        seconds=time.perf_counter()-start
        times.append(seconds)
        if values.shape!=(updates,) or not np.isfinite(values[-100:]).any(): raise ValueError('Bad return history')
        stride=max(1,int(updates*conf.get('TEST_INTERVAL',0.)))
        fresh=values[stride-1::stride]
        if alg.startswith('smax') and not np.all((fresh[np.isfinite(fresh)]>=0)&(fresh[np.isfinite(fresh)]<=1)):
            raise ValueError('SMAX win rate outside [0,1]')
        print(seed,seconds,updates*block,fresh[-1],flush=True)
        np.savez_compressed(out/f'seed{seed}.npz',step=np.arange(stride,updates+1,stride,dtype=np.int64)*block,
                            metric=fresh,key=np.asarray(key))
    info=dict(tag=tag,pbs_id=os.environ['PBS_JOBID'],config=conf,metric=specs[alg]['metric'],
              first_seed=int(first),seeds=int(nseeds),seconds=times,train_end=updates*block,
              device=jax.devices()[0].device_kind,jax=jax.__version__,
              files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('seed*.npz')})
    (out/'run.json').write_text(json.dumps(info,indent=2,default=lambda v:v.item()))

if __name__=='__main__':
    rows=[x.split() for x in Path('main.tsv').read_text().splitlines()]
    if sys.argv[1]=='--check':
        import traceback
        errors=[]
        for name in sys.argv[2:]:
            try:run(next(r for r in rows if r[1]==name),True)
            except Exception:
                errors.append(name)
                traceback.print_exc(limit=4)
        if errors:sys.exit('Check failed '+str(errors))
    else:run(rows[int(sys.argv[1])-1],False)
