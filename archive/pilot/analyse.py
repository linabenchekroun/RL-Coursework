"""Rebuild tables and plots from a complete, balanced screen. No training."""
import csv, hashlib, json, sys
from pathlib import Path
from itertools import product
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

suite=sys.argv[1] if len(sys.argv)>1 else "minatar"
local=suite=="minatar"
assert suite in ("minatar","atari")
games=["Breakout-MinAtar","Asterix-MinAtar"] if local else ["Amidar-v5","Qbert-v5"]
methods=["E0","E1","E2"]
labels=["E0   Original PQN","E1   Repeated actions","E2   Coordinated actions"]
colors=["#304761","#b54e18","#007972"]
if not local:
    methods.append("E3")
    labels=["E0  Original","E1  Repeated","E2  Coordinated","E3  Combined"]
    colors.append("#8551a0")
out=Path("results")
rows,phases,paired,summary=[],[],[],[]
curves={}
def write(name,records):
    with (out/f"{suite}_{name}.csv").open('w',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
for game,seed,mode in product(games,range(3),methods):
    root=out/suite/f"{game}_s{seed}_{mode}"
    meta=json.loads((root/"run.json").read_text())
    assert [meta[k] for k in ("suite","game","seed","mode")]==[suite,game,seed,mode]
    for file,digest in list(meta['scripts'].items())+[(root/'history.npz',meta['history_sha256'])]:
        # Original MinAtar and E0–E2 jobs were launched before the E3 CLI extension.
        if file=='run.py' and digest=='443895b1b244159466889e93645d34dd1190f0cafec3d345183e5fdd6e216d15':
            file='archive/run_v1.py'
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==digest, file
    with np.load(root/"history.npz") as h:
        d={k:h[k] for k in h.files}
    n=64 if local else 1220
    np.testing.assert_array_equal(d['env_step'],np.arange(1,n+1)*4096)
    np.testing.assert_array_equal(d['grad_steps'],np.arange(1,n+1)*64)
    if local:
        x=np.r_[0,d['env_step'][7::8]]
        y=np.r_[d['initial_return'],d['test/returned_episode_returns'][7::8]].astype(float)
    else:
        if mode=='E0':
            reference=meta
        else:
            for field in ['config','rng_key','source_sha256','device','versions']:
                assert meta[field]==reference[field], (game,seed,mode,field)
        x=d['env_step']
        y=100*d['test/normalized_returned_episode_returns'].astype(float)
    assert np.isfinite(y).all()
    curves[game,mode,seed]=y
    if local: assert curves[game,'E0',seed][0]==y[0]
    auc=np.sum(np.diff(x)*(y[1:]+y[:-1])*.5)/(x[-1]-x[0])
    obs=d['pilot_obs'].reshape(8*n,-1)
    ident=dict(game=game,seed=seed,mode=mode)
    cut=int(np.ceil(n*.1))
    for phase,sl in [('decay',slice(0,cut)),('floor',slice(cut,None)),('all',slice(None))]:
        def count(k):return float(d['pilot_'+k][sl].sum())
        def ratio(k,l):return count(k)/count(l) if count(l) else ''
        t=len(d['env_step'][sl])*32
        diag=dict(target=count('target')/t,occupancy=count('exploratory')/(128*t),
                  non_greedy=count('different')/(128*t),starts=count('starts'),
                  duration=ratio('exploratory','starts'),sampled_duration=ratio('duration_sum','starts'),
                  cut_by_reset=count('cuts'),multi_start=count('multi')/t,
                  duplicate_pairs=ratio('collisions','pairs'),distinct_fraction=ratio('distinct','possible'))
        phases.append(dict(**ident,phase=phase,**diag))
    if mode=='E0': base=d
    if mode=='E2':
        for col in ('pilot_starts','pilot_multi','pilot_possible','pilot_exploratory','pilot_pairs'):
            np.testing.assert_array_equal(d[col],base[col])
    if mode in ('E2','E3'):
        np.testing.assert_array_equal(d['pilot_distinct'],d['pilot_possible'])
    if mode=='E3':
        assert d['pilot_exploratory'].sum()>d['pilot_starts'].sum()
    rows.append(dict(**ident,auc=auc,final=y[-1],last_two=y[-2:].mean(),
                     distinct_snapshots=len(np.unique(np.ascontiguousarray(obs).view(np.dtype((np.void, obs.shape[1]*obs.itemsize))))),**diag,
                     seconds=meta['seconds'],steps_per_second=n*4096/meta['seconds']))
def group(g,m,col):
    return np.array([r[col] for r in rows if r['game']==g and r['mode']==m])
for game,mode in product(games,methods):
    line=dict(game=game,mode=mode)
    for col in ['auc','final','last_two','occupancy','duration','non_greedy','distinct_snapshots','steps_per_second']:
        vals=group(game,mode,col)
        line[col]=vals.mean()
        line[col+'_sd']=vals.std(ddof=1)
        if mode!='E0':
            delta=vals-group(game,'E0',col)
            paired.append(dict(game=game,comparison=mode+' minus E0',measure=col,
                seed0=delta[0],seed1=delta[1],seed2=delta[2],mean=delta.mean(),
                sample_sd=delta.std(ddof=1),positive=int(sum(delta>0))))
        if mode=='E3':
            interaction=(vals-group(game,'E1',col))-(group(game,'E2',col)-group(game,'E0',col))
            paired.append(dict(game=game,comparison='(E3 - E1) - (E2 - E0)',measure=col,
                seed0=interaction[0],seed1=interaction[1],seed2=interaction[2],mean=interaction.mean(),
                sample_sd=interaction.std(ddof=1),positive=int(sum(interaction>0))))
    summary.append(line)
    print(game,mode,*[f"{line[k]:.4f}" for k in ['auc','final','last_two','occupancy','duration','distinct_snapshots']])
for name,records in [('runs',rows),('phases',phases),('paired',paired),('summary',summary)]:
    write(name,records)

plt.rcParams.update({'font.size':10,'text.color':'#172c42','axes.labelcolor':'#32465b',
                     'xtick.color':'#425970','ytick.color':'#425970','axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#ccd6df','font.family':'DejaVu Sans',
                     'pdf.fonttype':42})
fig,axs=plt.subplots(2,2,figsize=(11.4,7.2),gridspec_kw={'height_ratios':[1.6,1]})
fig.subplots_adjust(left=.095,right=.965,top=.78,bottom=.155,hspace=.65,wspace=.28)
fig.text(.04,.935,('MinAtar' if local else 'Atari')+'   /   PQN pilot',size=18,weight='bold')
fig.text(.04,.89,f'Exploratory comparison   •   3 paired seeds   •   {n*4096:,} training decisions per run   •   8 greedy evaluation environments',size=10)
for j,game in enumerate(games):
    ax,b=axs[:,j]
    ax.set_title(game.split('-')[0],loc='left',weight='bold',pad=7)
    for i,mode in enumerate(methods):
        ys=np.stack([curves[game,mode,s] for s in range(3)])
        avg=ys.mean(0)
        sd=ys.std(0,ddof=1)
        t=x/(1000 if local else 1e6)
        ax.fill_between(t,avg-sd,avg+sd,color=colors[i],alpha=.09,linewidth=0)
        ax.plot(t,avg,color=colors[i],linewidth=2,label=labels[i],marker='o' if local else None,ms=4)
        if i:
            changes=group(game,mode,'auc')-group(game,'E0','auc')
            b.scatter(changes,[i-.14,i,i+.14],s=36,color=colors[i],zorder=3)
            b.scatter(changes.mean(),i,marker='D',s=128,facecolor='none',edgecolor=colors[i],lw=2,zorder=4)
    ax.set_xlim(0,t[-1])
    ax.set_xlabel('Training decisions ('+('thousands' if local else 'millions')+')')
    ax.set_ylabel('Greedy return' if local else 'Human-normalised score (%)')
    ax.grid(axis='y',alpha=.25)
    b.set_title('Change in average return vs original PQN',loc='left',fontsize=11,weight='bold')
    b.set_yticks(range(1,len(methods)),methods[1:])
    b.set_ylim(len(methods)-.5,.5)
    b.axvline(0,color='#72889a',lw=1)
    b.grid(axis='x',alpha=.25)
    bound=max(.01,np.max(np.abs([group(game,m,'auc')-group(game,'E0','auc') for m in methods]))*1.14)
    b.set_xlim(-bound,bound)
    b.set_xlabel('← Lower                         Higher →')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.973,.974),ncol=len(methods),frameon=False,columnspacing=1.1)
fig.text(.04,.043,'Lines show means with ±1 sample SD. Dots show individual seed differences in area under the curve divided by training span. Diamonds show means.',fontsize=9)
for ext in ['png','pdf']:
    fig.savefig(out/f'{suite}.{ext}',dpi=175)

if not local:
    from atari_checks import diagnostics
    diagnostics(games, methods, curves, phases, group, write, out, colors)
