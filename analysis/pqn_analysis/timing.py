"""CX3 classic-control and Pong histories. Run after the scheduler audit."""
from pathlib import Path
import hashlib
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .atari import tables, export, test
from .histories import save
from .reproduction import verify

RAW = Path('data/extension')
TRAIN = 'returned_episode_returns'
BLUE, RED, GREEN = '#205580', '#b34d21', '#007968'
SEEDS = [BLUE, RED, GREEN]


def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1e8ed', lw=.7)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#b8c5cf')
    ax.tick_params(labelsize=9, colors='#304a5d')


def seconds(log):
    times = re.findall(r'^real\s+(\d+)m([\d.]+)s\s*$', log, re.M)
    verify(len(times)==1, 'Expected one timed process')
    m, s = times[0]
    return 60*int(m)+float(s)


def dqn_episodes(text, tag):
    matches = re.findall(r'^global_step=(\d+), episodic_return=\[?\s*([+\-\d.eE]+)\s*\]?\s*$', text, re.M)
    verify(len(matches)==text.count('global_step=') and len(matches)>0,tag)
    step, score = np.asarray(matches, dtype=float).T
    verify(np.all(np.diff(step)>0) and 499000<=step[-1]<500000,tag)
    verify(np.isfinite(score).all(),tag)
    return step, score


def classic_control():
    ledger = pd.read_csv(tables/'all_jobs.csv')
    jobs = ledger[(ledger.state=='finished') & ledger.tag.notna()]
    fig, axes = plt.subplots(2,2,figsize=(11.6,7.1), gridspec_kw={'width_ratios':[1.45,1]})
    fig.subplots_adjust(left=.085, right=.97, bottom=.145, top=.825, wspace=.32, hspace=.52)
    fig.text(.035,.946,'Classic control on CX3',size=17,weight='bold',color='#192f45')
    fig.text(.035,.902,'Figure 8   /   Training returns and elapsed time on NVIDIA L40S   •   500,000 target steps per seed',size=10)
    records, bins, summaries = [], [], []
    ends = np.arange(25000,500001,25000)
    # Skip the first 8 rollouts so even 500-step episodes have ended in every lane.
    warmup = 8*2048
    source = hashlib.sha256(Path('../PQN/purejaxql/pqn_gymnax.py').read_bytes()).hexdigest()
    for i, task in enumerate(['CartPole-v1','Acrobot-v1']):
        left,right = axes[i]
        task_rows=jobs[jobs.task.eq(task)]
        base=task_rows[task_rows.family.eq('classic')]
        controls=task_rows[task_rows.family.eq('dqn')].sort_values('seed')
        verify(len(base)==1 and len(controls)>0 and controls.seed.is_unique,task)
        pqn=base.iloc[0]
        path=RAW/pqn.tag
        meta=json.loads((path/'run.json').read_text())
        verify(meta['source_sha256']==source and 'L40S' in meta['device'],pqn.tag)
        verify(len(set(map(tuple,meta['keys'])))==10,pqn.tag)
        pqn_time=float(meta['seconds_including_jit'])
        with np.load(path/'history.npz') as z:
            grid=z['env_step'][0].astype(int)
            stride=int(len(grid)*meta['config']['TEST_INTERVAL'])
            ix=(len(grid)//stride)*stride-1
            eval_end=z[test][:,ix].copy()
            train=z[TRAIN].copy()
        verify(grid[ix]==491520 and grid[-1]==499712 and train.shape==(10,244),pqn.tag)
        verify(np.isfinite(train).all() and np.isfinite(eval_end).all(),pqn.tag)
        times=[]
        for seed, y in enumerate(train):
            records.append(dict(task=task,method='PQN',tag=pqn.tag,job=pqn.job,seed_index=seed,
                last_observation_step=grid[-1],greedy_step=grid[ix],greedy_return=eval_end[seed],
                timing_scope='ten seeds in one batch',seconds=pqn_time))
            for end in ends:
                mask=(grid>max(warmup,end-25000))&(grid<=end)
                bins.append((task,'PQN',seed,end,int(mask.sum()),y[mask].mean()))
        for row in controls.itertuples():
            text=(RAW/row.tag/'train.log').read_text()
            verify('NVIDIA L40S' in text,row.tag)
            step,score=dqn_episodes(text,row.tag)
            elapsed=seconds(text)
            times.append(elapsed)
            records.append(dict(task=task,method='DQN',tag=row.tag,job=row.job,seed_index=row.seed,
                last_observation_step=int(step[-1]+1),episodes=len(step),
                timing_scope='one seed per process',seconds=elapsed))
            for end in ends:
                # CleanRL logs a zero-based step index.
                mask=(step>=max(warmup,end-25000))&(step<end)
                verify(mask.any(),row.tag+' empty bin')
                bins.append((task,'DQN',row.seed,end,int(mask.sum()),score[mask].mean()))
        data=pd.DataFrame(bins,columns=['task','method','seed_index','bin_end','observations','return_mean'])
        for name,col in [('PQN',BLUE),('DQN',RED)]:
            v=data[(data.task==task)&(data.method==name)].pivot(index='bin_end',columns='seed_index',values='return_mean')
            verify(v.notna().all().all() and len(v)==20,task)
            x=v.index.to_numpy()/1000
            mean=v.mean(axis=1).to_numpy()
            sd=v.std(axis=1,ddof=1).to_numpy()
            left.plot(x,mean,lw=2,color=col,label=f'{name}  ·  {v.shape[1]} seeds')
            left.fill_between(x,mean-sd,mean+sd,color=col,alpha=.13,linewidth=0)
            summaries.append(dict(task=task,method=name,seeds=v.shape[1],final_bin_mean=mean[-1],
                final_bin_sd=sd[-1],greedy_mean=eval_end.mean() if name=='PQN' else np.nan,
                greedy_sd=eval_end.std(ddof=1) if name=='PQN' else np.nan,
                timing_unit='10-seed batch' if name=='PQN' else '1-seed process',
                time_s=pqn_time if name=='PQN' else np.mean(times),
                time_sd_s=np.nan if name=='PQN' else np.std(times,ddof=1)))
        left.set(xlim=(0,500),xlabel='Training steps (thousands)',ylabel='Training return')
        left.set_title(task.split('-')[0],loc='left',weight='bold',fontsize=12)
        left.legend(loc='lower right',frameon=False,fontsize=9)
        right.set_title('Elapsed time by run',loc='left',weight='bold',fontsize=11)
        right.scatter([pqn_time],[1],c=BLUE,marker='D',s=44)
        right.scatter(times,np.linspace(-.2,.2,len(times)),c=RED,s=24,alpha=.9)
        right.text(pqn_time+10,1,f'{pqn_time:.1f} s',color=BLUE,va='center',weight='bold')
        right.text(np.mean(times),.36,f'{np.mean(times):.1f} s mean',color=RED,ha='center',weight='bold')
        right.set(yticks=[0,1],yticklabels=['DQN\none seed','PQN\n10 seeds'],xlim=(0,max(325,max(times)*1.07)),
                  ylim=(-.42,1.38),xlabel='Seconds')
        for ax in (left,right): axes_style(ax)
    fig.text(.04,.047,'Left   Mean ± 1 sample SD across seeds in 25k-step bins after step 16,384. PQN uses rollout metrics and DQN uses completed episodes.',size=9)
    fig.text(.04,.02,'Right   Each point is one timed run. PQN includes compilation. DQN also includes process startup. Timing scopes differ.',size=9)
    summary=pd.DataFrame(summaries)
    save(pd.DataFrame(records),tables/'figure8_seeds.csv')
    data['bin_start']=np.maximum(warmup,data.bin_end-25000)+1
    save(data,tables/'figure8_bins.csv')
    save(summary,tables/'figure8_summary.csv')
    return export(fig,'figure8_cx3'),summary


def pong():
    ledger=pd.read_csv(tables/'all_jobs.csv')
    jobs=ledger.query("family=='pqn' and task=='Pong-v5' and state=='finished'").sort_values('seed')
    verify(list(jobs.seed)==[0,1,2], 'Incomplete PQN Pong grid')
    fig,(left,mid,right)=plt.subplots(1,3,figsize=(12.6,4.8),gridspec_kw={'width_ratios':[1.15,1.15,.92]})
    fig.subplots_adjust(left=.062,right=.985,top=.73,bottom=.23,wspace=.32)
    fig.text(.03,.917,'PQN on Atari Pong',size=17,weight='bold',color='#192f45')
    fig.text(.03,.851,'Figure 11   /   NVIDIA L40S   •   3 seeds   •   39,993,344 frames per seed   •   DQN comparison pending',size=10)
    rows,curves=[],[]
    for row in jobs.itertuples():
        folder=RAW/row.tag
        cfg=json.loads((folder/'config.json').read_text())
        verify(cfg['SEED']==row.seed and cfg['ENV_NAME']==row.task and cfg['TOTAL_TIMESTEPS']==row.steps==10000000,row.tag)
        verify(cfg['EPS_TEST']==0 and cfg['TEST_ENVS']==8 and cfg['ENV_KWARGS']['frame_skip']==4,row.tag)
        d=pd.read_csv(folder/'history.csv').sort_values('env_step')
        log=(folder/'train.log').read_text()
        verify('NVIDIA L40S' in log,row.tag)
        np.testing.assert_array_equal(d.env_frame,d.env_step*4)
        np.testing.assert_array_equal(d.grad_steps,np.arange(1,len(d)+1)*64)
        verify(np.isfinite(d.to_numpy()).all() and d.elapsed_s.is_monotonic_increasing,row.tag)
        elapsed=float(re.search(r'Elapsed including JIT ([\d.]+)',log).group(1))
        verify(d.elapsed_s.iloc[-1]<=elapsed,row.tag)
        d=d.assign(seed=row.seed,job=row.job)
        curves.append(d)
        result=dict(seed=row.seed,job=row.job,tag=row.tag,frames=int(d.env_frame.iloc[-1]),
                    train_minutes=elapsed/60,final_greedy=d[test].iat[-1],final_training=d[TRAIN].iat[-1])
        for key,kind in [(test,'greedy'),(TRAIN,'training')]:
            hits=d.loc[d[key]>=20]
            result[kind+'_first20_min']=hits.elapsed_s.iat[0]/60 if len(hits) else np.nan
            result[kind+'_first20_frames']=hits.env_frame.iat[0] if len(hits) else np.nan
        rows.append(result)
        color=SEEDS[row.seed]
        for ax,x in [(left,d.elapsed_s/60),(mid,d.env_frame/1e6)]:
            ax.plot(x,d[test],color=color,alpha=.84,lw=1.05,label='Seed '+str(row.seed))
        g=result['greedy_first20_min']
        if np.isfinite(g):
            right.hlines(row.seed,0,g,color=color,lw=2)
            right.scatter(g,row.seed,color=color,s=35,zorder=3)
            right.text(g+.35,row.seed,f'{g:.2f}',va='center',color=color,weight='bold',size=10)
    for ax in (left,mid):
        ax.set(ylim=(-23,23),yticks=[-20,-10,0,10,20],xlim=(0,None))
        ax.axhline(20,ls=':',color='#526171',lw=.9)
    left.set_ylabel('Greedy evaluation return')
    left.set_xlabel('Elapsed minutes')
    mid.set_xlabel('Training frames (millions)')
    summary=pd.DataFrame(rows)
    right.set(ylim=(2.55,-.55),yticks=range(3),yticklabels=['Seed 0','Seed 1','Seed 2'],
              xlim=(0,max(13,summary.greedy_first20_min.max()+2.8)),xlabel='Elapsed minutes')
    right.axvline(4,color='#505b67',lw=1,ls='--')
    right.text(4,-.38,'4 min',size=9,ha='center',bbox={'fc':'white','ec':'none','pad':1})
    for ax,title in zip((left,mid,right),('Return over time','Return by frame','First return ≥ 20')):
        axes_style(ax)
        ax.set_title(title,loc='left',weight='bold',fontsize=11,pad=9)
    fig.legend(*left.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.982,.981),ncol=3,frameon=False)
    fig.text(.035,.057,'Each point in the right panel marks the first recorded greedy score of at least 20. The dashed line marks the paper’s four-minute reference.',size=9)
    save(summary,tables/'figure11_pong.csv')
    save(pd.concat(curves,ignore_index=True),tables/'figure11_curves.csv')
    return export(fig,'figure11_pong'),summary
