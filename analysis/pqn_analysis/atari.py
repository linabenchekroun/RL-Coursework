from .histories import raw, test, norm, save, pd, hashlib, Path
from importlib.metadata import version
import numpy as np
import matplotlib.pyplot as plt
import sys

# PQN random, human, Aitchison Table 12 random, Table 9 coefficient
refs = dict(Amidar=(5.8,1719.5,5.77,.0825), Bowling=(23.1,160.7,23.11,.0559),
    Frostbite=(65.2,4334.7,65.2,.0691), KungFuMaster=(258.5,22736.3,258.5,.0986),
    Riverraid=(1338.5,17118,1338.5,.0486), BattleZone=(2360,37187.5,2360,.1888),
    DoubleDunk=(-18.6,-16.4,-18.55,.0852), NameThisGame=(2292.3,8049,2292.35,.1287),
    Phoenix=(761.4,7242.6,761.4,.1643), Qbert=(163.9,13455,163.88,.0592))
tables = Path('tables')
tables.mkdir(exist_ok=True)
figures = Path('figures')
figures.mkdir(exist_ok=True)
budgets = (50000000,100000000)
commit = '47af6d7b35c89ddfe633aaf7341bdb8964cb7cce'

def audit(meta):
    keys = ['ENV_NAME','SEED','TOTAL_TIMESTEPS']
    done = meta.query("status=='finished'")
    config = done.drop(columns=keys+['run_id','run_name','SAVE_PATH','alg','TOTAL_TIMESTEPS_DECAY'])
    varying = config.nunique(dropna=False)
    varying.to_csv(tables/'config_unique_counts.csv')
    versions = {p:version(p) for p in ('wandb','numpy','pandas','matplotlib','ipykernel','scipy')}
    save(pd.DataFrame([dict(versions,python=sys.version,source_checked=commit)]),tables/'versions.csv')
    repeated = meta.duplicated(keys,keep=False)
    rows, curves = [], {}
    for i,r in meta.iterrows():
        g,s,b = r.ENV_NAME.removesuffix('-v5'),r.SEED,r.TOTAL_TIMESTEPS
        row = dict(run_id=r.run_id,game=g,seed=s,budget=b,status=r.status,issues='')
        rows.append(row)
        path = raw/f'{r.run_id}.csv'
        if r.status!='finished':
            row['issues']='unfinished'
            continue
        if not path.exists():
            row['issues']='missing history'
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            check = path.with_suffix('.sha256')
            row.update(sha256=digest,modified_utc=pd.Timestamp(path.stat().st_mtime,unit='s',tz='UTC'),
                       source='scan_history' if check.exists() else 'existing CSV')
            if check.exists() and digest!=check.read_text():
                raise ValueError('checksum mismatch')
            d = pd.read_csv(path).sort_values(['env_frame','_step'])
            e = d.dropna(subset=['env_frame',test])
            y = e.drop_duplicates('env_frame',keep='last').set_index('env_frame')
            train = d.dropna(subset=['env_frame','returned_episode_returns'])
            row.update(rows=len(d),train_frames=train.env_frame.nunique(),evaluations=len(y),
                       duplicate_eval=len(e)-len(y),steps=d.env_step.max(),frames=d.env_frame.max(),
                       eval_frame=y.index[-1],final_return=y[test].iloc[-1],runtime_s=d._runtime.max(),
                       cadence_frames=np.median(np.diff(y.index)))
            a,h,_,_ = refs[g]
            score = (y[test]-a)/(h-a)
            row.update(final_hns_pct=100*score.iloc[-1],max_error=(score-y[norm]).abs().max())
            grid = np.arange(1,b//4096+1)*16384
            checks = {
                'duplicate run': repeated.loc[i],
                'unexpected key': s not in range(3) or b not in budgets or r.ENV_NAME!=g+'-v5',
                'config': (varying>1).any() or r.TOTAL_TIMESTEPS_DECAY!=b or r.NUM_ENVS*r.NUM_STEPS!=4096,
                'identity': not all(d[k].eq(v).all() for k,v in dict(run_id=r.run_id,game=r.ENV_NAME,seed=s,training_budget=b).items()),
                'frame count': not (d.dropna(subset=['env_frame']).eval('env_frame == 4 * env_step')).all(),
                'nonfinite return': not np.isfinite(y[test]).all(),
                'evaluation config': r.TEST_ENVS!=8 or not r.TEST_DURING_TRAINING or r.NUM_ENVS!=128 or r.NUM_STEPS!=32,
                'training gap': not np.array_equal(train.env_frame.unique(),grid),
                'evaluation gap': not np.array_equal(y.index,grid),
                'normalisation': not np.allclose(score,y[norm],atol=1e-5,rtol=1e-5)}
            row['issues']=', '.join(k for k,v in checks.items() if v)
            if not row['issues']:
                curves[b,g,s]=y[test]
        except (ValueError,KeyError,IndexError,AttributeError,TypeError) as exc:
            row['issues']=str(exc)[:90]
    report = pd.DataFrame(rows)
    coverage = pd.DataFrame([(b,g,s,(b,g,s) in curves) for b in budgets for g in refs for s in range(3)],
                            columns=['budget','game','seed','usable'])
    save(report,tables/'audit.csv')
    save(coverage,tables/'coverage.csv')
    return report, coverage, curves

def export(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(figures/f'{name}.{ext}',dpi=240,bbox_inches='tight')
    plt.close(fig)
    return figures/f'{name}.png'

def plot(curves):
    images, summaries = [], []
    for b in budgets:
        games = [g for g in refs if all((b,g,s) in curves for s in range(3))]
        if not games:
            continue
        data = {g:pd.concat([curves[b,g,s] for s in range(3)],axis=1,join='inner',keys=range(3)) for g in games}
        tag = f'{b//1000000}M_steps'
        for g,v in data.items():
            last = v.iloc[-1]
            summaries.append(dict(budget=b,game=g,frames=v.index[-1],mean=last.mean(),sd=last.std(),
                                  **{f'seed{s}':last[s] for s in range(3)}))
        for individual in [True,False]:
            cols = min(2,len(games))
            n = (len(games)+cols-1)//cols
            fig,axes = plt.subplots(n,cols,figsize=(6*cols,2.45*n+1),squeeze=False,layout='constrained')
            for ax in axes.flat:
                ax.set_visible(False)
            for ax,(g,v) in zip(axes.flat,data.items()):
                ax.set_visible(True)
                x = v.index.to_numpy()/1e6
                if individual:
                    for s,c in enumerate(['#126497','#da681b','#008571']):
                        ax.plot(x,v[s],color=c,lw=.55,alpha=.8,label=f'Seed {s}',rasterized=True)
                else:
                    band(ax,x,v)
                ax.set_title(g,loc='left',fontsize=11)
                style(ax,b)
            fig.suptitle(f'PQN  /  {b//1000000}M training steps  /  '+('Individual seeds' if individual else 'Mean ± 1 sample SD across three seeds'))
            axes[0,0].legend(ncol=3,fontsize=8)
            fig.supxlabel('Training frames (millions)')
            fig.supylabel('Greedy evaluation return')
            images.append(export(fig,tag+('_seeds' if individual else '_mean')))
        if len(games)==10:
            pred = suite_score(data)
            out = pred.add_prefix('seed')
            out['mean'],out['sd'] = pred.mean(axis=1),pred.std(axis=1)
            save(out.reset_index(),tables/f'{tag}_estimate.csv')
            fig,ax = plt.subplots(figsize=(7,5.6),layout='constrained')
            def draw(values, label, color):
                x = values.index.to_numpy()/1e8
                m = values.mean(axis=1).to_numpy()
                d = values.std(axis=1).to_numpy()
                ax.fill_between(x,m-d,m+d,color=color,alpha=.18,rasterized=True)
                ax.plot(x,m,color=color,lw=.85,label=label,rasterized=True)
            draw(pred,'PQN · greedy evaluation','#398230')
            if b == 50_000_000:
                ppo = load_ppo()
                if not ppo.index.equals(pred.index):
                    raise ValueError("PPO and PQN frames do not match")
                draw(ppo,'PPO · training policy','#884c35')
                ax.set(ylim=(-12,252),yticks=[0,50,100,150,200,250])
                aligned = pd.concat([out.add_prefix('PQN_'),ppo.add_prefix('PPO_seed')],axis=1)
                aligned['PPO_mean'], aligned['PPO_sd'] = ppo.mean(axis=1),ppo.std(axis=1)
                save(aligned.reset_index(),tables/'figure4a.csv')
            ax.set(xlim=(-.03,b*4/1e8+.03),xticks=np.arange(0,b*4/1e8+.01,.5),
                   xlabel='Frames (×10⁸)',ylabel='Atari-10 score')
            ax.set_title('Atari-10   /   PQN and PPO' if b == 50_000_000 else 'Atari-10   /   PQN',loc='left',weight='bold')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',alpha=.15)
            ax.legend(loc='upper left',frameon=False,title='Mean ± 1 sample SD across 3 seeds',alignment='left')
            images.append(export(fig,tag+'_estimate'))

    summary = pd.DataFrame(summaries, columns=['budget','game','frames','mean','sd','seed0','seed1','seed2'])
    save(summary,tables/'final_returns.csv')
    return summary,images

def style(ax,b):
    ax.set_xlim(0,b*4/1e6)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.2)

def band(ax,x,v):
    m,d = v.mean(axis=1).to_numpy(),v.std(axis=1).to_numpy()
    ax.fill_between(x,m-d,m+d,color='#80c7cf',alpha=.55,label='±1 sample SD',rasterized=True)
    ax.plot(x,m,color='#164d6e',lw=.75,label='Mean (3 seeds)',rasterized=True)


def suite_score(data):
    if set(data)!=set(refs):
        raise ValueError('Ten games required')
    z = 0
    for game, v in data.items():
        _,human,random,w = refs[game]
        z += w*np.log10(1+(100*(v-random)/(human-random)).clip(lower=0))
    return 10**z-1


def load_ppo(by_game=False):
    """Validate the original CleanRL return lines and select exact shared frames."""
    import gzip
    import re
    meta = pd.read_csv(Path('data/records/ppo_submissions.csv'))
    expected = {(r.game,r.seed):r.job_id for r in meta.itertuples()}
    keys = {(g+'-v5',s) for g in refs for s in range(3)}
    if set(expected)!=keys or len(meta)!=30 or len(set(expected.values()))!=30:
        raise ValueError('Invalid PBS manifest')
    steps = np.arange(1,50_000_000//1024+1)*1024
    audit_rows, curves = [], {}
    with gzip.open('data/ppo_returns.log.gz','rt') as f:
        blocks = f.read().split('LOG ')
    for block in blocks[1:]:
        path,identity,body = block.split('\n',2)
        job,game,seed = identity.split()
        key = game,int(seed)
        if key in curves or expected.get(key)!=job or path!=f'{game}_s{seed}/train.log':
            raise ValueError(f'PPO identity mismatch {path}')
        rows = re.findall(r'^global_step=(\d+), avg_episodic_return=([^\n]+)$',body,re.M)
        x,y = np.array(rows,dtype=float).T
        if len(rows)!=body.count('\n') or not np.array_equal(x,steps) or not np.isfinite(y).all():
            raise ValueError(f'Incomplete PPO results for {job}')
        audit_rows.append(dict(job_id=job,game=game,seed=int(seed),updates=len(x),
                               steps=steps[-1],frames=4*steps[-1],last_return=y[-1]))
        curves[key] = pd.Series(y[3::4],index=pd.Index(steps[3::4]*4,name='env_frame'))
    if set(curves)!=keys:
        raise ValueError('Missing PPO runs')
    save(pd.DataFrame(audit_rows),tables/'ppo_audit.csv')
    data={g:pd.DataFrame({s:curves[g+'-v5',s] for s in range(3)}) for g in refs}
    return data if by_game else suite_score(data)
