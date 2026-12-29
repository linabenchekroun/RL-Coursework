"""Check paired settings and report diagnostic statistics before releasing later seeds."""
import sys, json
from pathlib import Path
import numpy as np
from check import check, require

def compare(folder,game,seed,smoke=False):
    summary={}
    for arm in (0,1,4):
        check(folder,game,seed,arm,smoke)
        d=Path(folder)/f'{game}_s{seed}_E{arm}'
        meta=json.loads((d/'run.json').read_text())
        if arm==0:
            ref=meta
        for field in ('config','rng_key','source_sha256','scripts','device','versions'):
            require(meta[field]==ref[field],field)
        with np.load(d/'history.npz') as z:
            raw=z['test/returned_episode_returns'].astype(float)
            x=z['env_step'].astype(float)
            y=raw if smoke else z['test/normalized_returned_episode_returns'].astype(float)*100
            require(np.isfinite(raw).all() and np.isfinite(y).all(),'nonfinite')
            w=max(1,len(x)//10)
            avg=np.sum(np.diff(x)*(y[1:]+y[:-1])*.5)/(x[-1]-x[0])
            summary[str(arm)]=dict(mean=float(avg),final=float(y[-1]),late=float(y[-w:].mean()),
                raw_peak=float(raw.max()),raw_late=float(raw[-w:].mean()),share=float(z['pilot_exploratory'].sum()/x[-1]))
    print(json.dumps(summary,indent=2))
    (Path(folder)/'paired.json').write_text(json.dumps(summary,indent=2))
    if not smoke and seed==3 and all(row['raw_peak']<=0 for row in summary.values()):
        sys.exit('No positive evaluation return across any policy. Inspect floor before spending on further seeds.')
if __name__=='__main__':
    compare(sys.argv[1],sys.argv[2],int(sys.argv[3]),'--smoke' in sys.argv)
