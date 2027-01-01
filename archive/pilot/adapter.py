"""Import the released learner, instrument only its sampling and output in memory."""
import hashlib, importlib, inspect, os, sys, textwrap
from pathlib import Path
from omegaconf import OmegaConf
import jax
import jax.numpy as jnp
import sampler

ROOT=Path(os.environ.get("PQN_ROOT",Path(__file__).resolve().parents[2]/"PQN"))
sys.path.insert(0,str(ROOT))
HASH={"minatar":"4c6d2789b641f50a862dce03b8b09b75b7a6a275469a1196270011d7cc12d72b",
      "atari":"2d8016ea6e607e1683c4e7e48fd5f20a0aba1483cf173dbedae65a6d384773ce"}

def config(suite,game,rollouts,seed):
    path=ROOT/"purejaxql/config/alg"/("pqn_"+suite+".yaml")
    c=OmegaConf.to_container(OmegaConf.load(path))
    steps=rollouts*4096
    c.update(ENV_NAME=game, TOTAL_TIMESTEPS=steps,TOTAL_TIMESTEPS_DECAY=steps,
             NUM_SEEDS=1,SEED=seed,WANDB_MODE="disabled",SAVE_PATH=None)
    if suite=="minatar":
        # Transfer only Atari's exploration schedule. Keep MinAtar's own PQN learner.
        c.update(EPS_FINISH=.001,TEST_NUM_ENVS=8,TEST_INTERVAL=.125)
    return c

def transform(src,suite):
    def once(a,b):
        nonlocal src
        if src.count(a)!=1: raise ValueError("Unexpected upstream code: "+a)
        src=src.replace(a,b)
    once("def train(rng):","def train(rng, mode):")
    once("last_obs, env_state, rng = carry","last_obs, env_state, memory, rng = carry")
    once("new_action = jax.vmap(eps_greedy_exploration)(_rngs, q_vals, eps)",
         'n = config["NUM_ENVS"]\n                new_action, memory, diag = sampler.sample(mode, _rngs, q_vals, eps, memory, n)')
    once("return (new_obs, new_env_state, rng), (transition, info)", """terminal = new_done[:n].astype(bool) | info["returned_episode"][:n].astype(bool)
                diag["cuts"] = (terminal & (memory[1]>0)).sum()
                memory = sampler.reset(memory, terminal)
                return (new_obs, new_env_state, memory, rng), (transition, info, diag)""")
    once("(transitions, infos) = jax.lax.scan(", "(transitions, infos, diag) = jax.lax.scan(")
    once("runner_state = (train_state, expl_state, test_metrics, _rng)",
         'runner_state = (train_state, (*expl_state, sampler.empty(config["NUM_ENVS"])), test_metrics, _rng)')
    # Fingerprint observations from the first eight training lanes once per rollout.
    obs = 'transitions.obs[0,:8,-1,12:76:4,::4] // 32' if suite=='atari' else 'transitions.obs[0,:8]'
    once('# report on wandb if required','''metrics.update({"pilot_"+k: v.sum() for k,v in diag.items()})
            metrics["pilot_obs"] = ('''+obs+''').astype(jnp.uint8)
            # report on wandb if required''')
    if suite=='minatar':
        once('test_metrics = get_test_metrics(train_state, _rng)','test_metrics = get_test_metrics(train_state, _rng)\n        initial_return = test_metrics["returned_episode_returns"]')
        once('return {"runner_state": runner_state, "metrics": metrics}', 'return {"runner_state": runner_state, "metrics": metrics, "initial": initial_return}')
    return src

def build(suite,cfg):
    module=importlib.import_module("purejaxql.pqn_"+suite)
    path=Path(module.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HASH[suite]:raise ValueError("PQN hash mismatch")
    src=transform(textwrap.dedent(inspect.getsource(module.make_train)),suite)
    scope=dict(vars(module), sampler=sampler)
    exec(compile(src,str(path)+" [pilot]","exec"),scope)
    return scope["make_train"](cfg)

