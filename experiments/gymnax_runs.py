"""Record the upstream PQN metrics offline for Figures 8 and 9, ten independent keys per game."""
from pathlib import Path
import sys, platform, argparse, time, json, importlib.metadata, hashlib, csv
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'PQN'))
import jax
import numpy as np
from omegaconf import OmegaConf
from purejaxql import pqn_gymnax, pqn_minatar

CLASSIC = ['CartPole-v1','Acrobot-v1']
MINATAR = [g+'-MinAtar' for g in ['Asterix','SpaceInvaders','Freeway','Breakout']]

def run(task):
    module, name = (pqn_gymnax,'pqn_cartpole') if task in CLASSIC else (pqn_minatar,'pqn_minatar')
    path = ROOT/'analysis'/'data'/'gymnax'/task
    if (path/'run.json').exists():
        print('Already recorded',task)
        return
    config_root = ROOT/'PQN'/'purejaxql'/'config'
    cfg = OmegaConf.to_container(OmegaConf.load(config_root/'config.yaml'))
    cfg.update(OmegaConf.to_container(OmegaConf.load(config_root/'alg'/f'{name}.yaml')))
    cfg.update(ENV_NAME=task, NUM_SEEDS=10, SEED=0, WANDB_MODE='disabled', SAVE_PATH=None)
    cfg.pop('alg')
    keys = jax.random.split(jax.random.PRNGKey(cfg['SEED']),cfg['NUM_SEEDS'])
    print('Training',task, cfg['TOTAL_TIMESTEPS'], 'per seed on',jax.devices(),flush=True)
    start = time.perf_counter()
    train = jax.jit(jax.vmap(module.make_train(cfg)))
    result = jax.block_until_ready(train(keys))
    elapsed = time.perf_counter()-start
    metrics = {k:np.asarray(v) for k,v in result['metrics'].items()}
    updates = int(cfg['NUM_UPDATES'])
    for name, matrix in metrics.items():
        if matrix.shape != (10,updates):
            raise ValueError(f'{name}: {matrix.shape}')
    grid = np.arange(1,updates+1)*cfg['NUM_ENVS']*cfg['NUM_STEPS']
    np.testing.assert_array_equal(metrics['env_step'],np.tile(grid,(10,1)))
    path.mkdir(parents=True,exist_ok=True)
    data = path/'history.csv'
    with data.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed_index',*metrics])
        for i in range(10):
            writer.writerows((i,*row) for row in zip(*(m[i] for m in metrics.values())))
    versions = {p:importlib.metadata.version(p) for p in ('jax','jaxlib','optax','flax','gymnax','numpy','chex','hydra-core','wandb','safetensors')}
    info = dict(config=cfg, keys=np.asarray(keys).tolist(), seconds_including_jit=elapsed,
        device=jax.devices()[0].device_kind,platform=platform.platform(),python=platform.python_version(),
        versions=versions, source_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        history_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    with (path/'run.json').open('x') as f:
        json.dump(info, f, indent=2, default=lambda v: v.item())
    print(task,'saved',elapsed, 'seconds',grid[-1],'steps',metrics['test/returned_episode_returns'][:,-1],flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tasks',nargs='+',choices=CLASSIC+MINATAR)
    for task in p.parse_args().tasks:
        run(task)
