"""Copy completed, allow-listed CX3 metrics from the extension. Never submit jobs."""
from pathlib import Path
import argparse, hashlib, json, os, re, subprocess, sys, tarfile, tempfile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
FILES=re.compile(r'(?:history\.(?:npz|csv)|run\.json|config\.json|seed[0-9]\.npz|train\.log|complete)')
REMOTE="""set -e
cd "$HOME/RL_coursework/paper_v2/results"
for d in */; do
    if [ -f "${d}run.json" ]; then
        for name in "${d}run.json" "${d}history.npz" "${d}"seed?.npz; do
            if [ -f "$name" ]; then printf '%s\\n' "$name"; fi
        done
    elif [ -f "${d}complete" ]; then
        for name in "${d}complete" "${d}history.csv" "${d}config.json" "${d}train.log"; do
            if [ -f "$name" ]; then printf '%s\\n' "$name"; fi
        done
    fi
done | tar -cf - -T -
"""

def check(condition,tag):
    if not condition:raise ValueError('Unverified output '+tag)

def audit(path,row):
    tag=row.tag
    meta=path/'run.json'
    if meta.exists():
        info=json.loads(meta.read_text())
        check(info['tag']==tag and info['pbs_id']==row.job,tag)
        cfg=info['config']
        check(int(cfg['TOTAL_TIMESTEPS'])==row.steps and int(cfg['SEED'])==row.seed,tag)
        block=int(cfg['NUM_ENVS']*cfg['NUM_STEPS'])
        steps=np.arange(1,row.steps//block+1,dtype=np.int64)*block
        if 'files' in info:
            check(set(info['files'])=={f'seed{i}.npz' for i in range(row.seed,row.seed+row.seeds)},tag)
            for filename,checksum in info['files'].items():
                p=path/filename
                check(hashlib.sha256(p.read_bytes()).hexdigest()==checksum,tag)
                with np.load(p,allow_pickle=False) as d:
                    k=max(1,int(len(steps)*cfg.get('TEST_INTERVAL',0)))
                    np.testing.assert_array_equal(d['step'],steps[k-1::k])
                    check(d['metric'].shape==d['step'].shape and np.isfinite(d['metric'][-1]),tag)
        else:
            f=path/'history.npz'
            check(hashlib.sha256(f.read_bytes()).hexdigest()==info['history_sha256'],tag)
            check(cfg['ENV_NAME']==row.task,tag)
            with np.load(f,allow_pickle=False) as d:
                np.testing.assert_array_equal(np.atleast_2d(d['env_step']),np.tile(steps,(row.seeds,1)))
                if row.family=='joint':
                    from pqn_analysis.crossq_results import validate
                    validate(row,info,d)
                key='returned_episode_returns' if row.family in ('mlp','replay') else 'test/returned_episode_returns'
                v=np.atleast_2d(d[key])
                check(v.shape==(row.seeds,len(steps)) and np.isfinite(v[:,-100:]).any(axis=1).all(),tag)
    else:
        check((path/'complete').is_file(),tag)
        lines=(path/'train.log').read_text(errors='replace').splitlines()
        check(f'{row.job} {tag} {row.seed} {row.steps}' in lines,tag)
        if row.family=='pqn':
            d=pd.read_csv(path/'history.csv').sort_values('env_step')
            np.testing.assert_array_equal(d.env_step,np.arange(4096,row.steps+1,4096))
            check(np.isfinite(d['test/returned_episode_returns']).all(),tag)
        elif row.family=='dqn':
            points=[int(m.group(1)) for line in lines if (m:=re.match(r'global_step=(\d+), episodic_return=',line))]
            check(bool(points) and .95*row.steps<=max(points)<=row.steps,tag)
        else:raise ValueError(tag)

def collect(user,socket=None):
    if not re.fullmatch('[a-zA-Z0-9_-]+',user):raise ValueError('Invalid user')
    schedule=pd.read_csv(HERE/'tables/all_jobs.csv').dropna(subset=['tag'])
    # A replacement has its own directory and receipt. Keep its original job in the ledger.
    retries=pd.read_csv(HERE.parent/'experiments/extension/timing_retries.tsv',sep='\t',
                        names='tag previous replacement directory submitted_utc reason'.split())
    for r in retries.itertuples():
        check(re.fullmatch(r'[a-zA-Z0-9_-]+',r.directory) and re.fullmatch(r'[a-zA-Z0-9_-]+',r.tag),r.tag)
        selected=schedule.tag.eq(r.tag)
        check(selected.sum()==1 and schedule.loc[selected,'job'].iat[0] in (r.previous,r.replacement),r.tag)
        schedule.loc[selected,'job']=r.replacement
    lookup={r.tag:r for r in schedule.itertuples()}
    ssh=['ssh','-o','StrictHostKeyChecking=yes']
    if socket:ssh+=['-S',socket,'-o','BatchMode=yes']
    ssh+=[user+'@login.cx3.hpc.imperial.ac.uk',REMOTE]
    with tempfile.TemporaryDirectory(dir=HERE/'data') as tmp:
        temp=Path(tmp)
        with subprocess.Popen(ssh,stdout=subprocess.PIPE) as remote:
            with tarfile.open(fileobj=remote.stdout,mode='r|') as stream:
                for member in stream:
                    tag,name=member.name.split('/',1)
                    check(tag in lookup and FILES.fullmatch(name) and member.isfile(),tag)
                    path=temp/tag
                    path.mkdir(exist_ok=True)
                    with (path/name).open('xb') as f:
                        import shutil
                        shutil.copyfileobj(stream.extractfile(member),f)
            check(remote.wait()==0,'SSH')
        # Only a finished retry can be collected. Keep the failed source log on CX3.
        for r in retries.itertuples():
            target=temp/r.tag
            check(not target.exists(),r.tag)
            cmd=f'cd "$HOME/RL_coursework/paper_v2/{r.directory}/results" && if test -f "{r.tag}/complete"; then cat "{r.tag}/train.log"; fi'
            log=subprocess.check_output(ssh[:-1]+[cmd])
            if log:
                target.mkdir()
                (target/'complete').touch()
                (target/'train.log').write_bytes(log)
        for path in temp.iterdir():
            audit(path,lookup[path.name])
            dest=HERE/'data/extension'/path.name
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                audit(dest,lookup[path.name])
            else:
                path.rename(dest)
        print('Verified extension result folders',len(list((HERE/'data/extension').glob('*'))))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('user')
    parser.add_argument('--socket')
    args=parser.parse_args()
    collect(args.user,args.socket)
