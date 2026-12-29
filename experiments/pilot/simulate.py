"""CPU sampler control, without rewards, network or resets. One 1,220-rollout horizon."""
import csv
from pathlib import Path
import numpy as np
import jax, jax.numpy as j
import sampler
n,a=128,6
@jax.jit
def simulate(mode):
    def step(mem,x):
        key=jax.random.fold_in(jax.random.PRNGKey(117),x)
        eps=1.-.999*j.minimum((x//32)/122.,1.)
        _,mem,d=sampler.sample(mode,jax.random.split(key,n+8),j.zeros((n+8,a)),j.full((n,),eps),mem,n)
        return mem,d
    return jax.lax.scan(step,sampler.empty(n),j.arange(1220*32))[1]
def main():
    out=Path("results")
    out.mkdir(exist_ok=True)
    with (out/'simulated.csv').open('w') as f,(out/'conditional.csv').open('w') as g:
        top,detail=csv.writer(f),csv.writer(g)
        top.writerow(['mode','phase','parallel_steps','target','occupancy','multi_start','effective_duration'])
        detail.writerow(['mode','phase','starts','observations','mean_distinct','mean_action_count_variance'])
        refs={}
        for mode in range(4):
            data={k:np.asarray(v) for k,v in simulate(j.int32(mode)).items()}
            for k in ['starts','exploratory','duration_sum']:
                if mode<2:refs[mode,k]=data[k]
                else:np.testing.assert_array_equal(refs[mode-2,k],data[k])
            if mode>=2:np.testing.assert_array_equal(data['distinct'],data['possible'])
            for phase,sl in [('decay',slice(0,122*32)),('floor',slice(122*32,None))]:
                d={k:v[sl] for k,v in data.items()}
                k=d['starts']
                row=['E'+str(mode),phase,len(k),d['target'].mean(),d['exploratory'].mean()/n,d['multi'].mean(),d['exploratory'].sum()/k.sum()]
                print(*row)
                top.writerow(row)
                var=(2*d['collisions']+k)/a-(k/a)**2
                for b in np.unique(k):
                    mask=k==b
                    detail.writerow([row[0],phase,b,mask.sum(),d['distinct'][mask].mean(),var[mask].mean()])
if __name__=='__main__':main()
