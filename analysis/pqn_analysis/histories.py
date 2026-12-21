from pathlib import Path
import time, os, hashlib
import pandas as pd

raw = Path('data/raw')
raw.mkdir(exist_ok=True, parents=True)
project = 'lina-b368-imperial-college-london/pqn_atari10_reproduction'
host = 'https://api.forge.coreweave.com'
test = 'test/returned_episode_returns'
norm = 'test/normalized_returned_episode_returns'
metadata = Path('data/records/metadata.csv')
metadata.parent.mkdir(parents=True,exist_ok=True)

def connect():
    import wandb
    return wandb.Api(overrides={'base_url':host},timeout=60)

def save(df,path):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        df.to_csv(tmp,index=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def inventory(refresh=False):
    base = pd.read_csv('data/records/atari10_metadata.csv')
    if refresh:
        rows = [{**{k:v for k,v in r.config.items() if k in base.columns},
                 'run_id':r.id,'run_name':r.name,'status':r.state}
                for r in connect().runs(project)]
        fresh = pd.DataFrame(rows)
        if not set(base.run_id)<=set(fresh.run_id):
            raise ValueError('Incomplete inventory refresh')
        save(fresh,metadata)
    if not metadata.exists():
        save(base,metadata)
    return pd.read_csv(metadata)

def fetch(meta):
    api = None
    for r in meta.query("status=='finished'").itertuples():
        path = raw/f'{r.run_id}.csv'
        if path.exists():
            continue
        for attempt in range(3):
            try:
                if api is None:
                    api = connect()
                run = api.run(f'{project}/{r.run_id}')
                df = pd.DataFrame(list(run.scan_history(page_size=500,use_cache=False)))
                if df.empty or df._step.max()<run.lastHistoryStep or test not in df:
                    raise ValueError('Incomplete history')
                df = df.assign(run_id=r.run_id,game=r.ENV_NAME,seed=r.SEED,training_budget=r.TOTAL_TIMESTEPS)
                if not path.exists():
                    save(df,path)
                    path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
                print(r.run_id,len(df),flush=True)
                break
            except Exception as err:
                print(r.run_id,type(err).__name__,[k for k in ("403","404","429","500","502","503","timeout","permission","parquet","history","connection","exists","not found","graphql","file","internal") if k in str(err).lower()],flush=True)
                if attempt<2:
                    time.sleep(2**attempt)

if __name__=='__main__':
    fetch(inventory())
