"""Rebuild additional paper comparisons from saved evidence, without contacting CX3."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .atari import export, tables, refs, raw, test
from .histories import save
from .report import paper_scores, palette

def verify(ok, message):
    if not ok:
        raise ValueError(message)

def scheduler(plan):
    base = Path('../experiments/extension')
    def read(file, cols):
        return pd.read_csv(base/file, sep='\t', names=cols.split(),keep_default_na=False)
    first=read('extra.tsv','tag family task seed seeds steps envs hours gate')
    timing=read('timing.tsv','tag family task seed steps hours gate').assign(seeds=1)
    main=read('main.tsv','tag family task seed seeds steps hours gate')
    variants=read('variants.tsv','tag family task seed steps hours gate').assign(seeds=1)
    detail=pd.concat([first,timing,main,variants],ignore_index=True)
    verify(len(detail)==264 and detail.seeds.sum()==986, 'Unexpected job grid')
    expanded=[(r.family,r.task,seed,r.steps,r.envs if pd.notna(r.envs) else 0)
              for r in detail.itertuples() for seed in range(r.seed,r.seed+r.seeds)]
    verify(len(set(expanded))==986, 'Overlapping seeds')
    receipts=pd.concat([read(f,'tag job') for f in ['jobs.tsv','timing_jobs.tsv','main_jobs.tsv','variant_jobs.tsv']])
    verify(set(detail.tag)==set(receipts.tag) and receipts.job.is_unique,'Receipt mismatch')
    detail=detail.merge(receipts,on='tag',validate='one_to_one')
    retries=read('timing_retries.tsv','tag previous replacement directory submitted_utc reason')
    verify(retries.tag.is_unique and retries.replacement.is_unique,'Duplicate timing retry')
    for r in retries.itertuples():
        mask=(detail.tag==r.tag)&(detail.job==r.previous)&(detail.family=='dqn')
        verify(mask.sum()==1 and r.replacement not in set(detail.job),'Invalid timing retry')
        detail.loc[mask,'pbs_id']=r.previous
        detail.loc[mask,'retry_pbs_id']=r.replacement
        detail.loc[mask,'job']=r.replacement
        detail.loc[mask,'gate']='-'
        detail.loc[mask,'evidence']='Prior attempt failed: '+r.reason
    ids=dict(zip(detail.tag,detail.job))
    detail['depends_on']=detail.gate.map(ids)
    verify((detail.depends_on.isna()==detail.gate.eq('-')).all(),'Unknown dependency')
    verify(all((r.gate=='-' or ids[r.gate]!=r.job) for r in detail.itertuples()),'Self dependency')
    current=Path('data/records/pbs_latest.csv')
    states=pd.read_csv(current if current.exists() else 'data/records/cx3_live.csv')
    verify(states.job.is_unique,'Duplicate PBS state')
    jobs=plan.retry_pbs_id.fillna(plan.pbs_id)
    verify(set(jobs.dropna()).isdisjoint(detail.job),'Duplicate ID between batches')
    verify(not plan.duplicated(['family','task','seed','steps','norm','input_norm','lambda']).any(),'Duplicate planned run')
    plan=plan.copy()
    plan['job']=jobs
    plan['seeds']=1
    all_jobs=pd.concat([plan,detail],ignore_index=True)
    ix=states.set_index('job')
    pbs=all_jobs.job.map(ix.pbs)
    all_jobs['pbs']=pbs
    all_jobs['snapshot_utc']=states.utc.iat[0]
    pending=~all_jobs.state.isin(['finished','failed','crashed'])
    all_jobs.loc[pending,'state']=pbs.map({'R':'running','Q':'queued','H':'held','E':'exiting','F':'ended, check logs','X':'ended, check logs'}).fillna('unconfirmed')[pending]
    names={'classic':'8 · PQN timing','minatar':'6e · MinAtar PQN','ppo':'9 · MinAtar PPO',
           'epsilon':'15 · high exploration','mlp':'6d · PQN MLP','sweep':'6e · parallelism',
           'joint':'6a · CrossQ-style','replay':'6d · replay','craft_ppo':'5b · PPO-RNN',
           'dqn':'4d, 8, 11 · DQN','pqn':'11 · PQN Pong'}
    from collect import audit as audit_extension
    for idx,row in all_jobs.dropna(subset=['tag']).iterrows():
        path=Path('data/extension')/row.tag
        if path.is_dir():
            audit_extension(path,row)
            all_jobs.loc[idx,'state']='finished'
            all_jobs.loc[idx,'evidence']='Validated extension history'
    all_jobs['group']=all_jobs.group.fillna(all_jobs.family.replace(names))
    for prefix,label in [('smax_','5c · '),('cook_','5d · '),('hanabi_','5e · ')]:
        mask=all_jobs.family.str.startswith(prefix)
        all_jobs.loc[mask,'group']=label+all_jobs.loc[mask,'family'].str.removeprefix(prefix).str.upper()
    if not current.exists():
        verify(set(states.job)<=set(all_jobs.job.dropna()),'Unmapped job in captured PBS records')
    verify(len(all_jobs)==794,'Missing job')
    verify(all_jobs.loc[all_jobs.state=='held','depends_on'].isin(all_jobs.job).all(),'Missing predecessor')
    save(all_jobs,tables/'all_jobs.csv')
    print('PBS snapshot',states.utc.iat[0], '· jobs may group several seeds')
    return pd.crosstab(all_jobs.group,all_jobs.state,margins=True)

def classic():
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    rows=[]
    for ax,task in zip(axes,['CartPole-v1','Acrobot-v1']):
        path=Path('data/gymnax')/task
        info=json.loads((path/'run.json').read_text())
        for key,file in [('history',path/'history.csv'),('source',Path('../PQN/purejaxql/pqn_gymnax.py'))]:
            verify(hashlib.sha256(file.read_bytes()).hexdigest()==info[key+'_sha256'],task+' hash mismatch')
        c=info['config']
        verify(c['ENV_NAME']==task and c['TOTAL_TIMESTEPS']==500000 and len(set(map(tuple,info['keys'])))==10,'Seed or budget mismatch')
        d=pd.read_csv(path/'history.csv')
        v=d.pivot(index='env_step',columns='seed_index',values=test)
        grid=np.arange(1,500000//2048+1)*2048
        np.testing.assert_array_equal(v.index,grid)
        np.testing.assert_array_equal(v.columns,range(10))
        stride=int(len(v)*c['TEST_INTERVAL'])
        v=v.iloc[stride-1::stride]
        verify(np.isfinite(v).all().all() and len(v)==20,'Incomplete classic control')
        for x,series in v.iterrows():
            rows.append(dict(task=task,step=x,train_end=grid[-1],mean=series.mean(),sd=series.std(),
                             **{f'seed{i}':val for i,val in series.items()}))
        x=v.index.to_numpy()/1000
        m,s=v.mean(axis=1).to_numpy(),v.std(axis=1).to_numpy()
        ax.fill_between(x,m-s,m+s,color=palette[0],alpha=.16)
        ax.plot(x,m,color=palette[0],marker='.',lw=1.8)
        ax.set(xlabel='Environment steps (thousands)',ylabel='Greedy evaluation return')
        ax.set_title(task.split('-')[0],loc='left',weight='bold')
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('PQN on classic control  ·  CPU  ·  mean ± 1 SD across 10 seeds',fontsize=12)
    df=pd.DataFrame(rows)
    save(df,tables/'figure8_pqn.csv')
    return export(fig,'figure8_pqn'),df.groupby('task').tail(1)

def baird():
    with np.load('data/baird.npz',allow_pickle=False) as z:
        data=z['values'].astype(float)
        labels=z['conditions']
        verify(data.shape==(5,2,10,5000) and np.isfinite(data).all() and len(set(map(tuple,z['keys'])))==10,'Bad Baird history')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    rows=[]
    for j,(ax,title) in enumerate(zip(axes,['Squared TD error','Mean squared Q across states and actions'])):
        for label,scores,color in zip(labels,data[:,j],palette+['#ad4b61']):
            y=scores.reshape(10,50,100).mean(axis=2)
            m,s=y.mean(axis=0),y.std(axis=0,ddof=1)
            x=np.arange(100,5001,100)
            ax.plot(x,m,label=label,color=color,lw=1.5)
            for step,avg,sd,seed_scores in zip(x,m,s,y.T):
                rows.append(dict(diagnostic=title,condition=label,end_step=step,mean=avg,sd=sd,
                                 **{f'seed{i}':v for i,v in enumerate(seed_scores)}))
        ax.spines[['right','top']].set_visible(False)
        ax.set(yscale='log',xlabel='Transitions',ylabel='Mean over 10 seeds (log scale)')
        ax.set_title(title,loc='left',weight='bold',fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False,fontsize=9)
    fig.suptitle('Baird’s counterexample  ·  reconstructed settings  ·  100-transition blocks',fontsize=12)
    table=pd.DataFrame(rows)
    save(table,tables/'baird.csv')
    return export(fig,'figure7a_baird'),table.query('end_step==5000')[['diagnostic','condition','mean','sd']]

def published_atari():
    t=pd.read_csv('data/table9_paper.csv').set_index('game')
    verify(len(t)==57 and t.index.is_unique,'Missing games in Table 9')
    t[['random','human']]=[paper_scores()[game] for game in t.index]
    checks=[]
    for alg,median,mean,count in [('pqn',245,1440,40),('rainbow',230,1461,43)]:
        h=100*(t[alg+'_paper']-t.random)/(t.human-t.random)
        t[alg+'_pct']=h
        checks.append(dict(algorithm=alg,median=h.median(),reported_median=median,mean=h.mean(),reported_mean=mean,above_human=(h>100).sum(),reported_count=count))
    t['relative_change']=t.pqn_pct/t.rainbow_pct-1
    t=t.sort_values('relative_change')
    verify(np.isfinite(t.to_numpy()).all(),'Invalid Table 9 normalisation')
    save(t.reset_index(),tables/'figure13_reference.csv')
    checks=pd.DataFrame(checks)
    save(checks,tables/'table3_reference_check.csv')
    fig,ax=plt.subplots(figsize=(14,5.6),layout='constrained')
    ax.bar(t.index,t.relative_change,color=np.where(t.relative_change<0,palette[1],palette[0]))
    ax.tick_params(axis='x',rotation=90,labelsize=7)
    ax.axhline(0,color='#596978',lw=.7)
    ax.spines[['right','top']].set_visible(False)
    ax.set_ylabel('PQN / Rainbow − 1 (normalised score ratio)')
    ax.set_title('Published Table 9 scores  ·  PQN at 400M frames vs Rainbow at 200M',loc='left',weight='bold')
    return export(fig,'figure13_reference'),checks

def independent_check(runs):
    # Independently parse the PPO log and use natural logs for the weighted geometric estimate.
    import gzip
    frames=np.arange(1,50000000//4096+1)*16384
    base=runs.query("budget==50000000 and issues==''")
    verify(len(base)==30 and not base.duplicated(['game','seed']).any(),'Incomplete PQN grid')
    scores=np.zeros((3,3,len(frames)))
    counts=np.zeros((3,3),int)
    def add(i,game,seed,values):
        _,human,random,weight=refs[game]
        scores[i,seed]+=weight*np.log1p(np.maximum(0,100*(values-random)/(human-random)))
        counts[i,seed]+=int(values[-1]>random)
    for r in base.itertuples():
        d=pd.read_csv(raw/(r.run_id+'.csv')).dropna(subset=['env_frame']).sort_values('env_frame')
        np.testing.assert_array_equal(d.env_frame,frames)
        np.testing.assert_array_equal(d.grad_steps,np.arange(1,len(frames)+1)*64)
        for i,column in enumerate([test,'returned_episode_returns']):
            add(i,r.game,r.seed,d[column].to_numpy())
    with gzip.open('data/ppo_returns.log.gz','rt') as f:
        seen=set()
        for line in f:
            verify(line.startswith('LOG '),'Bad PPO header')
            job,game,seed=next(f).split()
            verify((game,seed) not in seen,'Duplicate PPO key')
            seen.add((game,seed))
            values=np.fromiter((float(next(f).rsplit('=',1)[1]) for _ in range(len(frames)*4)),float)
            add(2,game.removesuffix('-v5'),int(seed),values[3::4])
    verify(len(seen)==30,'Missing PPO data')
    scores=np.expm1(scores)
    reported=pd.read_csv(tables/'figure4a.csv')
    np.testing.assert_array_equal(reported.env_frame,frames)
    for idx,name in [(0,'PQN'),(2,'PPO')]:
        np.testing.assert_allclose(scores[idx].T,reported[[name+'_seed'+str(s) for s in range(3)]],atol=1e-9,rtol=1e-10)
    rows=[]
    for label,v,c in zip(['PQN greedy','PQN training','PPO training'],scores,counts):
        for window,values in [('last frame',v[:,-1]),('last 10% of frames',v[:,frames>0.9*frames[-1]].mean(axis=1))]:
            rows.append(dict(policy=label,window=window,mean=values.mean(),sd=values.std(ddof=1),
                seed0=values[0],seed1=values[1],seed2=values[2],above_random_at_endpoint=c.sum()))
    df=pd.DataFrame(rows)
    save(df,tables/'atari10_sensitivity.csv')
    return df
