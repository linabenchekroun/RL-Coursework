"""Matched exploratory trials. Run one suite and game at a time; no W&B writes."""
import argparse, datetime, hashlib, importlib.metadata as md, json, platform, time, os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from adapter import build, config, HASH

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def train_game(suite,game,seeds,n,folder,only=None):
    if suite=="atari" and (len(seeds)!=1 or only is None):
        raise ValueError("EnvPool uses one process per condition and seed")
    if suite=="atari" and jax.default_backend()!="gpu": raise RuntimeError("GPU required for ALE")
    cfg=config(suite,game,n,seeds[0])
    trainer=build(suite,cfg)
    def run(key,mode):
        out=trainer(key,mode)
        result=out["metrics"]
        if "initial" in out:
            result["initial_return"]=out["initial"]
        return result
    tick=time.perf_counter()
    compiled=jax.jit(run).lower(jax.random.PRNGKey(0),jnp.int32(0)).compile()
    compile_s=time.perf_counter()-tick
    print(game, "compiled in", round(compile_s,2),flush=True)
    for seed in seeds:
        # Rotate order to spread first-use and thermal effects across conditions.
        for mode in ([(seed+i)%3 for i in range(3)] if only is None else [only]):
            target=folder/f"{game}_s{seed}_E{mode}"
            target.mkdir(parents=True,exist_ok=False)
            key=jax.random.PRNGKey(seed)
            if suite=="minatar": key=jax.random.split(key,1)[0]
            start=time.perf_counter()
            result=jax.block_until_ready(compiled(key,jnp.int32(mode)))
            elapsed=time.perf_counter()-start
            values={k:np.asarray(v) for k,v in result.items()}
            grid=np.arange(1,n+1)*4096
            np.testing.assert_array_equal(values["env_step"],grid)
            np.testing.assert_array_equal(values["grad_steps"],np.arange(1,n+1)*64)
            for k in ["test/returned_episode_returns","td_loss","pilot_exploratory","qvals"]:
                if not np.isfinite(values[k]).all():raise ValueError("invalid "+k)
            if mode in (0,2):np.testing.assert_array_equal(values["pilot_starts"],values["pilot_exploratory"])
            if mode in (2,3):np.testing.assert_array_equal(values["pilot_distinct"],values["pilot_possible"])
            if suite=="atari":
                np.testing.assert_array_equal(values["env_frame"],grid*4)
                if not np.isfinite(values["test/normalized_returned_episode_returns"]).all():raise ValueError("invalid normalised score")
            else:
                # The MinAtar upstream field named env_frame counts channels, not elapsed frames.
                values.pop("env_frame",None)
            history=target/"history.npz"
            np.savez_compressed(history,**values)
            libraries=["jax","jaxlib","optax","flax","numpy","chex","hydra-core","wandb","gymnax" if suite=="minatar" else "envpool"]
            info=dict(suite=suite,game=game,seed=seed,mode="E"+str(mode),config=dict(cfg,SEED=seed),
                rng_key=np.asarray(key).tolist(),compile_seconds=compile_s,seconds=elapsed,
                versions={pkg:md.version(pkg) for pkg in libraries},source_sha256=HASH[suite],
                scripts={p.name:sha(p) for p in Path(__file__).parent.glob("*.py") if p.stem in ("sampler","adapter","run")},
                device=jax.devices()[0].device_kind,platform=platform.platform(),job=os.environ.get("PBS_JOBID"),
                utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),history_sha256=sha(history))
            (target/"run.json").write_text(json.dumps(info,indent=2,default=lambda x:x.item()))
            print(target.name,round(elapsed,2),"seconds",grid[-1],"steps",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("suite",choices=["minatar","atari"])
    p.add_argument("game")
    p.add_argument("--rollouts",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--mode",type=int,choices=(0,1,4),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    train_game(args.suite,args.game,[args.seed] if args.seed is not None else [0,1,2],args.rollouts,args.output,args.mode)
