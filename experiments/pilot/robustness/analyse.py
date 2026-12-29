from pathlib import Path
import numpy as np
import csv
here=Path(__file__).resolve().parent
games=['Amidar','Qbert','Frostbite','Freeway','Venture']
arms=['E0','E1','E4']
seeds=list(range(3,8))
with np.load(here/'curves.npz') as f:
    fields=f['fields'].tolist()
    h=np.array([[[f[f'{g}-v5_s{s}_{a}'] for a in arms] for s in seeds] for g in games])
assert h.shape==(5,5,3,10,1220)
def get(k):
    return h[:,:,:,fields.index(k)]
x=get('env_step')[0,0,0]
assert np.all(get('env_step')==np.arange(1,1221)*4096)
score=get('test/normalized_returned_episode_returns')*100
raw=get('test/returned_episode_returns')
train=get('returned_episode_returns')
def mean_auc(y):
    return ((y[...,1:]+y[...,:-1])/2).mean(-1)
auc=mean_auc(score)
tail=score[..., -122:].mean(-1)
def first(y):
    return np.where((y>0).any(-1),x[np.argmax(y>0,-1)],np.nan)
def exposure(sl):
    return get('pilot_exploratory')[...,sl].mean(-1)*100/4096
if __name__=='__main__':
    for i,g in enumerate(games):
        print(g,'early/late exposure',exposure(slice(122))[i].mean(0).round(3),exposure(slice(122,None))[i].mean(0).round(3))
        if g in ('Venture','Freeway'):
            print('first eval',first(raw)[i].T,'train',first(train)[i].T,'last 10% raw',raw[i,:,:,-122:].mean(-1).T.round(2))
            print('raw deciles',raw[i].mean(0).reshape(3,10,-1).mean(-1).round(2))
    for b in (0,2):
        d=auc[:,:,1]-auc[:,:,b]
        print('vs',arms[b],d.mean(),d.mean(1),np.median(d),np.delete(d,3,axis=0).mean())
        print('no freeway by seed',np.delete(d,3,axis=0).mean(0))
    def save(name,head,rows):
        with (here/name).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
    def fmt(v):
        return round(float(v),6) if np.isfinite(v) else ''
    indices=list(np.ndindex(5,5,3))
    series=[auc,score[...,-1],tail,first(raw),first(train),exposure(slice(None)),exposure(slice(122)),exposure(slice(122,None)),get('pilot_different').mean(-1)*100/4096,get('pilot_exploratory').sum(-1)/get('pilot_starts').sum(-1)]
    save('runs.csv',['game','seed','arm','mean_hns','final_hns','last10_hns','first_positive_eval_decision','first_positive_training_return_decision','exploratory_pct','early_pct','late_pct','non_greedy_pct','realised_duration'],
         ([games[i],seeds[j],arms[k]]+[fmt(v[i,j,k]) for v in series] for i,j,k in indices))
    contrasts=[(1,0),(1,2),(2,0)]
    rows=[]
    by_game=[]
    for i,j in contrasts:
        contrast=arms[i]+' minus '+arms[j]
        for metric,values in [('mean_hns',auc),('last10_hns',tail),('final_hns',score[...,-1])]:
            delta=values[:,:,i]-values[:,:,j]
            for g,d in zip(games,delta):
                by_game.append([contrast,metric,g,*map(fmt,d),fmt(d.mean()),fmt(d.std(ddof=1)),int((d>0).sum())])
            for g in ['none']+games:
                v=delta if g=='none' else np.delete(delta,games.index(g),axis=0)
                rows.append([contrast,metric,g,fmt(v.mean()),int((v>0).sum()),v.size])
    save('sensitivity.csv',['contrast','metric','omitted_game','mean_delta','positive','total'],rows)
    save('paired.csv',['contrast','metric','game',*seeds,'mean','sample_sd','positive'],by_game)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.size':10,'text.color':'#162e43','axes.labelcolor':'#162e43',
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#b9c7cc','xtick.color':'#486074','ytick.color':'#486074','pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(11,4.8))
    fig.subplots_adjust(left=.1,right=.98,bottom=.28,top=.77,wspace=.34)
    fig.text(.035,.914,'Action repetition in PQN',fontsize=17,weight='bold')
    fig.text(.035,.853,'Five paired seeds per game   /   4,997,120 training decisions per run',color='#486074')
    colors=['#526780','#007869','#c85d21']
    names=['Standard','Repeat','Redraw']
    a=ax[0]
    a.set_title('A   Change in training-average score',loc='left',fontsize=11,weight='bold',pad=10)
    a.axvline(0,color='#657384',lw=1)
    a.grid(axis='x',color='#e2e9ed',lw=.7)
    a.set_axisbelow(True)
    for k,comp in enumerate((0,2)):
        col=['#007869','#c85d21'][k]
        for i,d in enumerate(auc[:,:,1]-auc[:,:,comp]):
            ypos=4-i+.16-.32*k
            a.scatter(d,ypos+np.linspace(-.066,.066,5),s=18,color=col,alpha=.58)
            a.scatter(d.mean(),ypos,color=col,marker='D',edgecolor='white',s=55,zorder=4)
    a.set_yticks(range(5),games[::-1])
    a.set_xlim(-30,60)
    a.set_xticks([-20,0,20,40,60])
    a.tick_params(length=0,pad=6)
    a.set_xlabel('Human-normalised score difference (points)',labelpad=8)
    a.legend(handles=[Line2D([],[],color=c,marker='D',ls='',label=l) for c,l in zip(colors[1:],['Repeat minus standard','Repeat minus redraw'])],loc='upper center',bbox_to_anchor=(.47,-.24),ncol=2,frameon=False,fontsize=9,handletextpad=.2,columnspacing=.8)
    a=ax[1]
    a.set_title('B   Freeway during training',loc='left',fontsize=11,weight='bold',pad=10)
    a.grid(axis='y',color='#e2e9ed',lw=.7)
    a.set_axisbelow(True)
    for k,c in enumerate(colors):
        curves=raw[3,:,k].reshape(5,20,61).mean(-1)
        a.plot(x.reshape(20,61).mean(1)/1e6,curves.mean(0),label=names[k],color=c,lw=2,marker=['o','s','^'][k],ms=3.3)
    a.tick_params(length=0,pad=5)
    a.set(xlim=(0,5),ylim=(0,32),ylabel='Mean greedy return (raw score)')
    a.set_xlabel('Training decisions (millions)',labelpad=8)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=3,frameon=False,fontsize=9,columnspacing=1)
    fig.text(.035,.043,'A   Dots show seed pairs. Diamonds show means.     B   Each point averages 61 rollouts across five seeds. Higher is better.',fontsize=9,color='#486074')
    for ext in ['pdf','png']:
        fig.savefig(here/('persistence.'+ext),dpi=175)

