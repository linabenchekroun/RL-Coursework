"""Recalculate paper comparisons from archived seed summaries with Python 3."""
import csv, statistics as st
from pathlib import Path
data=Path(__file__).parent/'data'
def read(name):
    with (data/name).open() as f: return list(csv.DictReader(f))
runs=read('diagnostics.csv')
games=sorted({r['game'] for r in runs})
d={(r['game'],r['arm'],int(r['seed'])):r for r in runs}
assert len(d)==len(runs)==75
for r in read('runs.csv'):
    if r["policy"] not in ("E0","E1","E4"): continue
    for k in ['mean_hns','last10_hns','final_hns','realised_duration']:
        assert abs(float(r[k])-float(d[r['game'],r['policy'],int(r['seed'])][k]))<0.00001
def report(label,x):
    m=st.mean(x)
    sd=st.stdev(x)
    print(label, 'mean %.5f SD %.5f'%(m,sd),end=' ')
    if len(x)==5:
        h=2.7764451052*sd/5**.5
        print('95%% CI %.4f to %.4f'%(m-h,m+h),end='')
    print()
for key in ['mean_hns','last10_hns','final_hns','exploratory_pct','early_pct','non_greedy_pct','realised_duration','first_positive_eval_decision']:
    for group in [games]+[[g] for g in games]+([sorted(set(games)-{g}) for g in games] if key=='mean_hns' else []):
        if key=='first_positive_eval_decision' and group!=['Freeway']: continue
        v={a:[st.mean(float(d[g,a,s][key] or 'nan') for g in group) for s in range(3,8)] for a in ['E0','E1','E4']}
        print(key,group)
        for a in v:report(a,v[a])
        for a,b in [('E1','E0'),('E1','E4'),('E4','E0')]:
            report(a+' minus '+b,[x-y for x,y in zip(v[a],v[b])])
rows=[r for r in read('atari10_sensitivity.csv') if r['window']=='last frame']
for r in rows[:2]:
    report(r['policy']+' minus PPO',[float(r['seed'+str(j)])-float(rows[2]['seed'+str(j)]) for j in range(3)])
for g in ['Freeway','Frostbite']:
    for arm in ['mu15','mu25','fixed3']:
        raw={(r['policy'],int(r['seed'])):float(r['mean_hns']) for r in read('runs.csv') if r['game']==g}
        report(g+' '+arm+' minus reference',[raw[arm,j]-raw['E1',j] for j in range(3,8)])
