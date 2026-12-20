"""Record callback timestamps alongside PQN returns without uploading to W&B."""
from pathlib import Path
import sys,time,csv,json
import jax
from omegaconf import OmegaConf
from purejaxql import pqn_atari as pqn
if jax.default_backend()!='gpu': raise RuntimeError('GPU required')
seed,steps=map(int,sys.argv[1:])
config=OmegaConf.to_container(OmegaConf.load(Path(pqn.__file__).parent/'config/alg/pqn_atari.yaml'))
config.update(ENV_NAME='Pong-v5',SEED=seed,NUM_SEEDS=1,TOTAL_TIMESTEPS=steps,TOTAL_TIMESTEPS_DECAY=steps,
              WANDB_MODE='offline',WANDB_LOG_ALL_SEEDS=False)
Path('config.json').write_text(json.dumps(config))
with open('history.csv','x') as f:
    writer=csv.writer(f)
    names=['env_step','env_frame','grad_steps','returned_episode_returns','test/returned_episode_returns']
    writer.writerow(['elapsed_s',*names])
    def record(metrics,step):
        writer.writerow([time.perf_counter()-start,*[float(metrics[name]) for name in names]])
    pqn.wandb.log=record
    key=jax.random.PRNGKey(seed)
    start=time.perf_counter()
    result=jax.block_until_ready(jax.jit(pqn.make_train(config))(key))
    jax.effects_barrier()
    print('Elapsed including JIT',time.perf_counter()-start)
    assert int(result['metrics']['env_step'][-1])==steps//4096*4096
with open('history.csv') as f:
    assert sorted(int(float(row['env_step'])) for row in csv.DictReader(f))==list(range(4096,steps+1,4096))
