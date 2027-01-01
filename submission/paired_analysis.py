"""Rebuild PQN contrasts. Run with Python 3.11, pandas, numpy and scipy."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import os
os.chdir(Path(__file__).resolve().parent)
runs=pd.read_csv('runs.csv')
assert len(runs)==105 and not runs.duplicated(['game','seed','policy']).any()
main=np.load('main-curves.npz',allow_pickle=False)
follow=np.load('duration-curves.npz',allow_pickle=False)
assert list(main['fields'])==list(follow['fields'])
print(main['fields'])
assert list(main['fields'][4:6])==['pilot_exploratory','pilot_different']
data=[]
for r in runs.itertuples():
    archive=main if r.policy in ['E0','E1','E4'] else follow
    z=archive[f'{r.game}-v5_s{r.seed}_{r.policy}'].astype(float)
    assert z.shape==(10,1220) and np.isfinite(z).all()
    np.testing.assert_array_equal(z[0],4096*np.arange(1,1221))
    assert ((0<=z[5])&(z[5]<=z[4])&(z[4]<=4096)).all()
    h=z[1]*100
    vals=[((h[:-1]+h[1:])/2).mean(),h[-122:].mean(),h[-1],100*z[4].mean()/4096,100*z[4,:122].mean()/4096]
    np.testing.assert_allclose(vals,[r.mean_hns,r.last10_hns,r.final_hns,r.exposure,r.early_exposure],rtol=1e-6,atol=1e-7)
    data.append([r.game,r.seed,r.policy,*vals,100*z[5].mean()/4096])
metrics=['time_average','last_10pct','last','exploration','early_exploration','non_greedy']
d=pd.DataFrame(data,columns=['game','seed','policy']+metrics)
d.to_csv('measurements.csv',index=False)
pol=['E0','E1','E4']
base=d[d.policy.isin(pol)]
assert len(base)==75
v=base.groupby(['seed','policy'])[metrics].mean()
v.groupby('policy').agg(['mean','std']).to_csv('policy_means.csv')
print(v.groupby('policy')[['time_average','exploration','non_greedy']].agg(['mean','std']).to_string())
games=sorted(base.game.unique())
rows=[]
def compare(group,metric,df,arms,n_seeds=5):
    table=df.pivot(index=['game','seed'],columns='policy',values=metric)
    for a,b in arms:
        delta=(table[a]-table[b])
        assert delta.notna().all() and len(delta)==len(table.index.get_level_values('game').unique())*n_seeds
        x=delta.groupby('seed').mean()
        assert x.index.tolist()==list(range(3,8))
        low,high=t.interval(.95,df=n_seeds-1,loc=x.mean(),scale=x.sem()) if x.std()>0 else (x.mean(),x.mean())
        rows.append(dict(group=group,metric=metric,contrast=a+' minus '+b,mean=x.mean(),sd=x.std(),low95=low,high95=high,**{'seed_'+str(s):a for s,a in x.items()}))
pairs=[('E1','E0'),('E1','E4'),('E4','E0')]
for key in metrics: compare('five games',key,base,pairs)
for g in games:
    compare('omit '+g,'time_average',base[base.game!=g],pairs)
    compare(g,'time_average',base[base.game==g],pairs)
for g in ['Freeway','Frostbite']:
    for key in ['time_average','exploration','non_greedy']:
        compare(g+' duration',key,d[d.game==g],[('mu15','E1'),('mu25','E1'),('fixed3','E1')])
out=pd.DataFrame(rows)
out.to_csv('paired_contrasts.csv',index=False)
print(out[(out.metric=='time_average') | (out.group=='five games')].iloc[:,:7].round(3).to_string(index=False))
end=pd.read_csv('five-games.csv')
checks=pd.read_csv('verified-runs.csv')
for r in end.itertuples():
    scores=checks[checks.game==r.game].sort_values('seed')
    assert list(scores.seed)==[0,1,2] and (scores.frames==399998976).all()
    np.testing.assert_allclose([scores.last_greedy_return.mean(),scores.last_greedy_return.std()],[r.mean,r.sample_sd],atol=1e-6)
print('400M reproduction checked')
