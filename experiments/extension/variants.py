"""Figure 6 reconstructions. Adapt a private in-memory copy of the pinned source."""
from pathlib import Path
import ast,hashlib,types,sys

def adapt(path,kind):
    src=Path(path).read_text()
    def change(before,after):
        nonlocal src
        if src.count(before)!=1:raise RuntimeError('Source changed: '+before[:48])
        src=src.replace(before,after)
    if kind=='replay':
        # Flat replay stores just one observation per time and lane. Recover successors
        # from adjacent observations in the same environment, including the terminal mask.
        change('        # TRAINING LOOP','''        import flashbax as fbx
        size=config["NUM_ENVS"]
        assert size==1024 and config["NUM_STEPS"]==1 and not config["Q_LAMBDA"]
        replay=fbx.make_trajectory_buffer(max_length_time_axis=1000000//size,
            min_length_time_axis=2, sample_batch_size=size, add_batch_size=size,
            sample_sequence_length=2, period=1)

        # TRAINING LOOP''')
        change('train_state, expl_state, test_metrics, rng = runner_state','train_state, expl_state, test_metrics, rng, memory = runner_state')
        change('            expl_state = tuple(expl_state)','''            expl_state = tuple(expl_state)
            obs,act,rew,end=transitions.obs,transitions.action,transitions.reward,transitions.done
            item=tuple(jnp.swapaxes(v,0,1) for v in (obs,act,rew,end))
            memory=replay.add(memory,item)
            def draw(_):
                x,a,r,d=replay.sample(memory,jax.random.fold_in(rng,437)).experience
                return Transition(obs=x[None,:,0],action=a[None,:,0],reward=r[None,:,0],
                    done=d[None,:,0],next_obs=x[None,:,1],q_val=transitions.q_val)
            transitions=jax.lax.cond(replay.can_sample(memory),draw,lambda _:transitions,None)''')
        change('runner_state = (train_state, tuple(expl_state), test_metrics, rng)','runner_state = (train_state, tuple(expl_state), test_metrics, rng, memory)')
        change('        runner_state = (train_state, expl_state, test_metrics, _rng)','''        sample=(expl_state[0][0],jnp.int32(0),jnp.float32(0),jnp.bool_(False))
        memory=replay.init(sample)
        runner_state = (train_state, expl_state, test_metrics, _rng, memory)''')
    elif kind=='joint':
        # Mirror the released Craftax one-step update in the Atari BatchNorm network.
        change('                            minibatch.obs,','                            jnp.concatenate((minibatch.obs,minibatch.next_obs)),')
        change('                        chosen_action_qvals = jnp.take_along_axis(','''                        q_vals, future = jnp.split(q_vals,2)
                        target = minibatch.reward + config["GAMMA"]*(1-minibatch.done)*jax.lax.stop_gradient(future.max(axis=-1))
                        chosen_action_qvals = jnp.take_along_axis(''')
    else:raise ValueError(kind)
    ast.parse(src)
    return src

if __name__=='__main__':
    import os,json,time,numpy as np,jax
    from omegaconf import OmegaConf
    kind,task,seed=sys.argv[1:4]
    p=Path.home()/'RL_coursework/PQN/purejaxql'
    name='pqn_craftax' if kind=='replay' else 'pqn_atari'
    source=p/(name+'.py')
    text=adapt(source,kind)
    m=types.ModuleType('pqn_variant')
    m.__file__=str(source)
    sys.modules[m.__name__]=m
    exec(compile(text,str(source),'exec'),m.__dict__)
    cfg=OmegaConf.to_container(OmegaConf.load(p/'config/alg'/(name+'.yaml')))
    cfg.update(ENV_NAME=task,SEED=int(seed),NUM_SEEDS=1,WANDB_MODE='disabled',SAVE_PATH=None)
    if kind=='joint':cfg.update(NORM_TYPE='batch_norm',LAMBDA=0.)
    key=jax.random.PRNGKey(int(seed))
    if kind=='replay':key=jax.random.split(key,1)[0]
    trainer=m.make_train(cfg)
    def train(key):return trainer(key)['metrics']
    if '--check' in sys.argv:
        print(jax.eval_shape(train,key)['env_step'])
        sys.exit()
    if jax.default_backend()!='gpu':raise RuntimeError('GPU required')
    start=time.perf_counter()
    data=jax.block_until_ready(jax.jit(train)(key))
    elapsed=time.perf_counter()-start
    block=cfg['NUM_STEPS']*cfg['NUM_ENVS']
    np.testing.assert_array_equal(data['env_step'],np.arange(1,int(cfg['TOTAL_TIMESTEPS'])//block+1)*block)
    metric='test/returned_episode_returns' if kind=='joint' else 'returned_episode_returns'
    if not np.isfinite(np.asarray(data[metric])[-100:]).any():raise ValueError('No valid returns')
    np.savez_compressed('history.npz',**data)
    info=dict(tag=os.environ['TAG'],config=cfg,kind=kind,seconds_including_jit=elapsed,
              pbs_id=os.environ['PBS_JOBID'],device=jax.devices()[0].device_kind,
              source_sha256=hashlib.sha256(text.encode()).hexdigest(),
              history_sha256=hashlib.sha256(Path('history.npz').read_bytes()).hexdigest())
    Path('run.json').write_text(json.dumps(info,indent=2,default=lambda v:v.item()))
