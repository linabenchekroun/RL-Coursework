"""Plot complete groups and make missing observations explicit."""
import ast
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import trim_mean
from .atari import tables, refs, suite_score, export, load_ppo
from .histories import test, norm, save

win = 'test/returned_won_episode'
labels = {'sm':'SMAX','al':'Atari · λ','an':'Atari · norm','cr':'Craftax','a57':'Atari · other 47'}
palette=['#145675','#da7524','#009477','#8355a3']
def paper_scores():
    tree=ast.parse(Path('../PQN/purejaxql/utils/atari_wrapper.py').read_text())
    scores=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='ATARI_SCORES')
    return {k.removesuffix('-v5'):v for k,v in scores.items()}
def inventory():
    plan=pd.read_csv(Path('data/records/cx3_20261220.csv'))
    receipts=pd.read_csv(Path('data/records/retries.csv')).set_index('row')
    if not receipts.index.is_unique or not receipts.job.is_unique: raise ValueError('Duplicate submission')
    waiting=plan.row.isin(receipts.index)
    assert set(plan[waiting].row)==set(receipts.index) and not plan[waiting].state.eq('finished').any()
    plan.loc[waiting,'retry_pbs_id']=plan.loc[waiting,'row'].map(receipts.job)
    plan.loc[waiting,'state']='held'
    plan['depends_on']=plan.row.map(receipts.parent)
    plan['group']=plan.family.replace(labels)
    ix=plan.family.eq('PQN Atari-10')
    plan.loc[ix,'group']+=' · '+(plan.loc[ix,'steps']//1000000).astype(str)+'M'
    plan['logged_run']=''
    for path in sorted(Path('data').glob('*_runs.csv')):
        d=pd.read_csv(path)
        for r in d.itertuples():
            if r.family=='base':
                which=ix & plan.task.eq(r.ENV_NAME) & plan.seed.eq(r.SEED) & plan.steps.eq(r.TOTAL_TIMESTEPS)
            else:
                which=plan.row.eq(r.row) & plan.family.eq(r.family)
            if which.sum()!=1: raise ValueError('No unique match for '+r.run_id)
            if r.state=='failed' and not r.retry and plan.loc[which,'retry_pbs_id'].notna().all():continue
            if r.state=='finished' and plan.loc[which,'logged_run'].iat[0]:
                raise ValueError('Duplicate result '+r.run_id)
            if r.state=='finished' or not plan.loc[which,'logged_run'].iat[0]:
                plan.loc[which,['state','logged_run']]=[r.state,r.run_id]
    plan['row']=plan.row.astype('Int64')
    source=Path('data/records/pbs_latest.csv')
    if not source.exists():source=Path('data/records/cx3_live.csv')
    if source.exists():
        latest=pd.read_csv(source).set_index('job')
        pbs=plan.retry_pbs_id.fillna(plan.pbs_id).map(latest.pbs)
        pending=~plan.state.isin(['finished','failed','crashed'])
        translated=pbs.map({'F':'ended, check logs','Q':'queued','R':'running','H':'held','E':'exiting','X':'ended, check logs'}).fillna('unconfirmed')
        plan.loc[pending,'state']=translated[pending]
        print('Latest PBS refresh',latest.utc.iloc[0])
    save(plan,tables/'tracker.csv')
    return plan
def status(plan):
    t=pd.crosstab(plan.group,plan.state).reindex(columns=['finished','queued','held','running','failed']+sorted(set(plan.state)-{'finished','queued','held','running','failed'}),fill_value=0)
    t['total']=t.sum(axis=1)
    t.loc['All']=t.sum()
    return t
def read_extra(plan):
    results={}; rows=[]
    for family in labels:
        p=Path('data')/(family+'_runs.csv')
        if not p.exists():continue
        runs=pd.read_csv(p).query("state=='finished'")
        for r in runs.to_dict('records'):
            rid=r['run_id']
            expected=plan.loc[plan.row.eq(r['row'])].iloc[0]
            f=Path('data/series')/(rid+'.csv')
            if not f.exists():
                raise ValueError('Run curves.py before reporting '+rid)
            if hashlib.sha256(f.read_bytes()).hexdigest()!=f.with_suffix('.sha256').read_text():
                raise ValueError('History checksum mismatch '+rid)
            d=pd.read_csv(f)
            g=r['MAP_NAME'] if family=='sm' else r['ENV_NAME']
            target=expected.task if family!='cr' else 'Craftax-Symbolic-v1'
            assert r['SEED']==expected.seed and g==target and expected.family==family and expected.logged_run==rid
            assert (d.game==g).all() and (d.seed==r['SEED']).all() and (d.run_id==rid).all()
            assert (d.training_budget==expected.steps).all() and r['TOTAL_TIMESTEPS']==r['TOTAL_TIMESTEPS_DECAY']==expected.steps
            k=r['NUM_ENVS']*r['NUM_STEPS']
            grid=np.arange(1,int(expected.steps//k)+1)*k
            assert np.array_equal(grid,d.env_step) and grid[-1]==r['env_step']
            if family in ('al','an','a57'):
                assert expected.norm==r['NORM_TYPE'] and np.isclose(float(expected['lambda']),r['LAMBDA'])
                assert r['EPS_TEST']==0 and r['TEST_ENVS']==8 and k==4096 and (d.env_frame==4*d.env_step).all()
                metric=test
                a,h=paper_scores()[g[:-3]]
                assert np.allclose((d[test]-a)/(h-a),d[norm],rtol=1e-5,atol=1e-5)
                series=d.set_index('env_frame')[test]
            elif family=='sm':
                metric=win
                stride=int(len(grid)*r['TEST_INTERVAL'])
                assert d[win].between(0,1).all() and stride>0
                series=d.set_index('env_step')[win].iloc[stride-1::stride]
            else:
                metric='returned_episode_returns'
                assert expected.norm==r['NORM_TYPE'] and str(expected.input_norm)==str(r['NORM_INPUT'])
                series=d.set_index('env_step')[metric]
            assert np.isfinite(series).all() and np.isclose(d[metric].iloc[-1],r[metric])
            results[int(r['row'])]=series
            rows.append(dict(row=int(r['row']),family=family,run_id=rid,seed=r['SEED'],task=g,
                 condition=r['NORM_TYPE'] if family=='an' else r['LAMBDA'] if family=='al' else family,
                 metric=metric,evaluations=len(series),final_x=series.index[-1],value=series.iloc[-1]))
    audit=pd.DataFrame(rows)
    save(audit,tables/'extra_audit.csv')
    return results,audit
def band(ax,x,v,color,label):
    m=v.mean(axis=1).to_numpy()
    sd=v.std(axis=1).to_numpy()
    ax.plot(x,m,color=color,lw=1.2,label=label,rasterized=True)
    ax.fill_between(x,m-sd,m+sd,color=color,alpha=.13,rasterized=True)
def style(ax,title):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
    ax.set_title(title,loc='left',fontsize=10,weight='bold')
def suites(curves,extra,audit):
    # Include only full three-seed groups in all comparisons.
    base={g:pd.DataFrame({s:curves[50000000,g,s] for s in range(3)}) for g in refs}
    ppo=load_ppo(by_game=True)
    groups={'PQN':base,'PPO':ppo}
    for (group,g),v in audit.query("family in ['an','al']").groupby(['condition','task']):
        if set(v.seed)=={0,1,2} and len(v)==3:
            label={'none':'No norm','batch_norm':'BatchNorm'}.get(group,'λ '+str(group))
            groups.setdefault(label,{})[g[:-3]]=pd.DataFrame({r.seed:extra[r.row] for r in v.itertuples()})
    from . import crossq_results
    joint=crossq_results.curves(refs)
    if joint:groups[crossq_results.LABEL]=joint
    return groups
def panels(groups,conditions,name,title,only_complete=False):
    games=[g for g in refs if not only_complete or all(g in groups.get(c,{}) for c in conditions)]
    if not games:return None
    ncols=min(len(games),3 if len(games)==3 else 2)
    fig,axes=plt.subplots((len(games)+ncols-1)//ncols,ncols,figsize=(12,2.35*((len(games)+ncols-1)//ncols)+1.25),squeeze=False)
    for ax in axes.flat:ax.set_visible(False)
    handles={}
    for g,ax in zip(games,axes.flat):
        ax.set_visible(True)
        for c,color in zip(conditions,palette):
            if g not in groups.get(c,{}): continue
            v=groups[c][g]
            band(ax,v.index/1e6,v,color,c)
            handles[c]=ax.lines[-1]
        style(ax,g)
        ax.set_xlim(0,200)
    fig.suptitle(title,x=.08,ha='left',weight='bold')
    fig.legend(handles.values(),handles.keys(),loc='upper right',ncol=2,frameon=False,fontsize=9)
    fig.supxlabel('Training frames (millions)',fontsize=10)
    fig.supylabel('Episode return',fontsize=10)
    fig.tight_layout(rect=(.025,.04,1,1-.55/fig.get_figheight()))
    return export(fig,name)
def ablations(groups):
    rows=[]
    for c,game_data in groups.items():
        for g,d in game_data.items():
            v=d.iloc[-1]
            rows.append(dict(condition=c,game=g,mean=v.mean(),sd=v.std(),seed0=v[0],seed1=v[1],seed2=v[2]))
    summary=pd.DataFrame(rows)
    save(summary,tables/'atari_endpoints.csv')
    keys=['PQN','BatchNorm','No norm','CrossQ-style','λ 0.0','λ 0.3','λ 0.9']
    complete={k:suite_score(groups[k]) for k in keys if len(groups.get(k,{}))==10}
    for tag,conds in [('6a',keys[:4]),('6c',[keys[0],*keys[4:]])]:
        if all(k in complete for k in conds):
            fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
            for k,col in zip(conds,palette):
                v=complete[k]
                band(ax,v.index/1e6,v,col,k)
            style(ax,'Atari-10 · '+tag)
            ax.legend(frameon=False)
            ax.set(xlabel='Frames (millions)',ylabel='Atari-10 estimate')
            yield export(fig,'figure'+tag)
def smax(extra,audit):
    t=audit.query("family=='sm'").copy()
    earlier=pd.read_csv('data/nm7expil.csv')
    assert np.array_equal(earlier.env_step,np.arange(1,611)*16384) and earlier[win].between(0,1).all()
    earlier=earlier.set_index('env_step')[win].iloc[29::30]
    extra=dict(extra)
    extra[0]=earlier
    t=pd.concat([t,pd.DataFrame([dict(row=0,task='2s3z',seed=0,value=earlier.iloc[-1])])],ignore_index=True)
    assert not t.duplicated(['task','seed']).any()
    maps=list(pd.read_csv(Path('data/records/reproduction_jobs.csv')).query("family=='sm'").task.unique())
    fig,axes=plt.subplots(3,3,figsize=(11,7),layout='constrained')
    all_maps=[]
    for ax,g in zip(axes.flat,maps):
        subset=t[t.task.eq(g)]
        n=len(subset)
        style(ax,f'{g}    {n}/10 seeds')
        ax.set(ylim=(0,1),xlim=(0,10))
        if not n:continue
        v=pd.DataFrame({r.seed:extra[r.row] for r in subset.itertuples()})
        assert v.notna().all().all() and v.shape[1]==n
        for seed in v:ax.plot(v.index/1e6,v[seed],color='#54a59f',alpha=.50,lw=.8)
        ax.plot(v.index/1e6,v.mean(axis=1),color=palette[0],lw=2)
        all_maps.append(v)
    fig.suptitle('SMAX · PQN-VDN     |     individual seeds and observed mean',weight='bold')
    fig.supxlabel('Training steps (millions)')
    fig.supylabel('Greedy win rate')
    paths=[export(fig,'figure17_smax')]
    # Balance the panel over the same seed indices on all maps.
    shared=sorted(set.intersection(*(set(v.columns) for v in all_maps))) if len(all_maps)==9 else []
    if len(shared)>=2:
        matrix=np.stack([v[shared].to_numpy() for v in all_maps],axis=1)
        x=all_maps[0].index.to_numpy()
        verify_grid=all(np.array_equal(x,v.index) for v in all_maps)
        if not verify_grid:raise ValueError('SMAX grid mismatch')
        iqm=trim_mean(matrix.reshape(len(x),-1),.25,axis=1)
        # Stratify by map, resampling seed trajectories and preserving time dependence.
        rng=np.random.default_rng(20261220)
        n=len(shared)
        samples=rng.integers(n,size=(2000,9,n))
        bt=matrix[:,np.arange(9)[None,:,None],samples]
        ci=np.percentile(trim_mean(bt.reshape(len(x),2000,-1),.25,axis=2),[2.5,97.5],axis=1)
        final=n==10 and shared==list(range(10))
        suffix='' if final else '_partial'
        save(pd.DataFrame(dict(step=x,iqm=iqm,low=ci[0],high=ci[1],maps=9,seeds_per_map=n,
                              seeds=' '.join(map(str,shared)))),tables/('smax_iqm'+suffix+'.csv'))
        fig,ax=plt.subplots(figsize=(7.3,4.4),layout='constrained')
        ax.fill_between(x/1e6,*ci,color=palette[0],alpha=.18,label='95% bootstrap interval')
        ax.plot(x/1e6,iqm,color=palette[0],marker='.',lw=2,label='PQN-VDN')
        ax.set(xlabel='Training steps (millions)',ylabel='Win rate IQM',ylim=(0,1.03),xlim=(0,10))
        style(ax,('SMAX' if final else 'SMAX · preliminary')+f'  /  9 maps × {n} seeds')
        ax.legend(loc='lower right',frameon=False)
        paths.append(export(fig,'figure5c_smax'+suffix))
    return paths,t.groupby('task').value.agg(['count','mean','std'])

def full_atari(curves,extra,audit):
    reference=pd.read_csv('data/table9_paper.csv').set_index('game')
    scores=paper_scores()
    data={(g,s):v for (b,g,s),v in curves.items() if b==100000000}
    for r in audit.query("family=='a57'").itertuples():data[r.task[:-3],r.seed]=extra[r.row]
    reference['n']=[sum((g,s) in data for s in range(3)) for g in reference.index]
    for s in range(3):
        reference['seed'+str(s)]=[data[g,s].iloc[-1] if (g,s) in data else np.nan for g in reference.index]
    reference['measured']=reference[['seed0','seed1','seed2']].mean(axis=1,skipna=False)
    reference['difference']=reference.measured-reference.pqn_paper
    save(reference.reset_index(),tables/'table9.csv')
    paths=[]
    if reference.n.eq(3).all() and len(reference)==57:
        games=reference.index
        matrix=np.stack([np.stack([100*(data[g,s].values-scores[g][0])/(scores[g][1]-scores[g][0]) for s in range(3)]) for g in games])
        frames=data[games[0],0].index
        medians=np.median(matrix,axis=0).T
        h=matrix[:,:,-1].mean(axis=1)
        save(pd.DataFrame({'frame':frames,'median':medians.mean(axis=1),'sd':medians.std(axis=1,ddof=1)}),tables/'figure4b.csv')
        save(pd.DataFrame([dict(mean=h.mean(),median=np.median(h),above_human=(h>100).sum())]),tables/'atari57.csv')
        fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        band(axs[0],frames/1e6,pd.DataFrame(medians),palette[0],'PQN')
        axs[0].set(xlabel='Frames (millions)',ylabel='Median human-normalised score (%)')
        style(axs[0],'4b · Full Atari suite')
        thresholds=np.linspace(0,500,501)
        axs[1].plot(thresholds,(h[:,None]>thresholds).mean(axis=0)*100)
        axs[1].axvline(100,ls='--',color='grey')
        axs[1].set(xlabel='Threshold (% of human score)',ylabel='Games exceeding threshold (%)')
        style(axs[1],'4c · Score profile at 400M frames')
        paths.append(export(fig,'figure4bc'))
    return reference,paths

def craftax(plan,extra):
    t=plan.query("family=='cr' and state=='finished'")
    groups=[]
    for (norm_type,inp),group in t.groupby(['norm','input_norm']):
        if set(group.seed)==set(range(10)) and len(group)==10:
            v=pd.DataFrame({r.seed:extra[r.row] for r in group.itertuples()})
            groups.append((f'{norm_type}, input norm {inp}',v))
    if not groups:return []
    fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
    for i,(label,v) in enumerate(groups):
        band(ax,v.index/1e9,v,plt.get_cmap('tab10')(i),label)
    style(ax,'Craftax · PQN-RNN · raw return across ten seeds')
    ax.set(xlabel='Training steps (billions)',ylabel='Training episode return')
    ax.legend(frameon=False,fontsize=8)
    return [export(fig,'craftax_raw')]
