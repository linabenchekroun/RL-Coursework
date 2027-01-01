"""Build vector and raster versions of the figures for the PQN study. All inputs are local."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
for d in ['pdf','png','preview','tables']:
    (ROOT/d).mkdir(exist_ok=True)
G=['Amidar','Qbert','Frostbite','Freeway','Venture']
titles=['Amidar','Q*bert','Frostbite','Freeway','Venture']
pol=['E0','E1','E4']
laws=['mu15','E1','mu25','fixed3']
seeds=range(3,8)
ink='#1c2630'
grid='#dce2e5'
muted='#475563'
green='#378541'
blue='#195eb4'
orange='#c25416'
brown='#855540'
colors=[green,blue,orange]
markers=['o','s','^']
labels=[r'PQN ($\epsilon$-greedy)',r'PQN ($\epsilon z$-greedy)','Resampling control']
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.spines.right':False,
 'axes.spines.top':False,'axes.linewidth':.72,'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
 'axes.titleweight':'bold','text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,
 'xtick.color':ink,'ytick.color':ink,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
 'xtick.major.size':2.6,'ytick.major.size':2.6,'xtick.major.pad':3,'ytick.major.pad':3,
 'xtick.major.width':.6,'ytick.major.width':.6,'axes.axisbelow':True,
 'legend.fontsize':9,'legend.frameon':False,'lines.solid_capstyle':'round',
 'pdf.fonttype':42,'ps.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
r=pd.read_csv(DATA/'runs.csv').set_index(['game','policy','seed']).sort_index()
raw=np.load(DATA/'main-curves.npz',allow_pickle=False)
follow=np.load(DATA/'duration-curves.npz',allow_pickle=False)
assert len(r)==105 and r.index.is_unique
np.testing.assert_array_equal(raw['fields'],follow['fields'])
def history(g,p,s):
    src=raw if p in pol else follow
    return src[f'{g}-v5_s{s}_{p}']
def score(g,p,metric='mean_hns'):
    return r.loc[(g,p),metric].reindex(seeds).values
def arr(p,metric='mean_hns'):
    return np.stack([score(g,p,metric) for g in G])
def stats(y):
    return y.mean(-1),y.std(-1,ddof=1)
def curve(g,p):
    return np.array([history(g,p,s)[1]*100 for s in seeds])
for (g,p,s),row in r.iterrows():
    h=history(g,p,s)
    assert h.shape==(10,1220) and np.isfinite(h).all()
    np.testing.assert_array_equal(h[0],np.arange(1,1221)*4096)
    y=h[1]*100
    np.testing.assert_allclose([row.mean_hns,row.final_hns,row.last10_hns,row.exposure],
                  [((y[:-1]+y[1:])*.5).mean(),y[-1],y[-122:].mean(),h[4].mean()*100/4096],atol=1.e-7)
x=history(G[0],'E0',3)[0]*4/1e6
atari=pd.read_csv(DATA/'figure4a.csv')
sens=pd.read_csv(DATA/'atari10_sensitivity.csv')
assert len(atari)==12207 and atari.env_frame.iloc[-1]==199999488
for k in ('PQN','PPO'):
    val=atari[[k+f'_seed{i}' for i in range(3)]].to_numpy().T
    for v,suffix in zip(stats(val.T),['mean','sd']):
        np.testing.assert_allclose(v,atari[k+'_'+suffix].values,atol=1e-7)
def axes_grid(a,axis='y'):
    a.grid(axis=axis,color=grid,lw=.48)
    if axis=='x':
        a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0,pad=5)
    else:
        a.spines['left'].set_position(('outward',3))
    a.spines['bottom'].set_position(('outward',2))
def title(a,t):
    a.set_title(t,pad=6)
def legend(fig,line=True,y=.99):
    handles=[Line2D([],[],color=c,lw=1.25 if line else 0,marker=m,markersize=4.8,
                    mec='white',mew=.4,label=l) for c,m,l in zip(colors,markers,labels)]
    fig.legend(handles=handles,ncol=3,loc='upper center',bbox_to_anchor=(.5,y),
               handlelength=1.85 if line else .9,columnspacing=1.8,handletextpad=.5,borderaxespad=0)
def band(a,x,y,col,marker=None,offset=0,width=1.1,alpha=.14):
    mean,sd=stats(y.T)
    a.fill_between(x,mean-sd,mean+sd,lw=0,color=col,alpha=alpha,zorder=1)
    a.plot(x,mean,c=col,linewidth=width,marker=marker,ms=3.6,markevery=(offset,10),
           mew=.35,mec='white',zorder=3)
def point(a,v,y,c,m='o',horizontal=True,ms=5):
    mn,sd=stats(v)
    args=(mn,y) if horizontal else (y,mn)
    a.errorbar(*args,**({'xerr':sd} if horizontal else {'yerr':sd}),fmt=m,c=c,ms=ms,
        elinewidth=1.05,capsize=2.3,capthick=.85,mec='white',mew=.45,zorder=4)
def save(fig,name):
    for folder,dpi,ext in [('preview',158,'png'),('pdf',300,'pdf'),('png',500,'png')]:
        fig.savefig(ROOT/folder/(name+'.'+ext),dpi=dpi)
    plt.close(fig)
    print(name,flush=True)
def atari10():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.05,2.55),gridspec_kw={'width_ratios':[1.34,1]})
    fig.subplots_adjust(left=.092,right=.979,top=.85,bottom=.23,wspace=.37)
    title(a,'(a)  Atari-10 learning curves');axes_grid(a)
    for k,c in [('PPO',brown),('PQN',green)]:
        y=atari[[k+f'_seed{i}' for i in range(3)]].to_numpy().T
        band(a,atari.env_frame.to_numpy()/1e6,y,c,width=.78,alpha=.18)
    a.set(xlim=(0,200),ylim=(0,215),xticks=[0,50,100,150,200],yticks=[0,50,100,150,200],
          xlabel='Emulator frames (millions)',ylabel='Estimated median HNS (%)')
    a.legend(handles=[Line2D([],[],color=c,lw=1.6,label=l) for c,l in
              [(green,'PQN, greedy'),(brown,'PPO, training')]],loc='lower right',handlelength=1.6,fontsize=8.4)
    title(b,'(b)  Scores at 200M frames'); axes_grid(b)
    v=sens[sens.window=='last frame'][['seed0','seed1','seed2']].values
    for i,(vals,c) in enumerate(zip(v,[green,green,brown])):
        x0=i-.10
        b.scatter(x0+np.array([.14,.21,.28]),vals,s=12,fc='white',ec=c,lw=.8,zorder=3)
        point(b,vals,x0,c,'D',False,5.1)
        b.text(i,207,f'{vals.mean():.1f}',ha='center',va='center',color=c,fontsize=9.4,weight='bold')
    b.set(xlim=(-.47,2.5),ylim=(110,216),yticks=[120,140,160,180,200],xticks=range(3),
          xticklabels=['PQN\ngreedy','PQN\ntraining','PPO\ntraining'],ylabel='Estimated median HNS (%)')
    save(fig,'01-atari10')
def learning(block=20):
    assert block in (1,20)
    fig,axs=plt.subplots(2,3,figsize=(7.05,4.48))
    fig.subplots_adjust(top=.846,left=.097,bottom=.122,right=.98,hspace=.48,wspace=.294)
    legend(fig)
    ys=np.stack([[curve(g,p) for p in pol] for g in G])
    y6=np.concatenate([ys,ys.mean(0,keepdims=True)])
    ticks=[[0,5,10,15,20],[0,10,20,30,40],[0,15,30,45,60],[0,25,50,75,100],[0,1,2,3],[0,10,20,30,40]]
    fig.text(.018,.493,'Human-normalised score (%)',rotation=90,va='center',ha='center',fontsize=10)
    fig.text(.535,.014,'Emulator frames (millions)',va='bottom',ha='center',fontsize=10)
    for i,(a,g,Y) in enumerate(zip(axs.flat,titles+['Five-game mean'],y6)):
        axes_grid(a);title(a,'('+chr(i+97)+')  '+g)
        for j in [0,2,1]:
            band(a,x.reshape(-1,block).mean(1),Y[j].reshape(5,-1,block).mean(-1),colors[j],markers[j] if block==20 else None,j*3,width=(1.08 if block==20 else .53))
        a.set(xticks=[0,5,10,15,20],yticks=ticks[i],xlim=(0,20))
        a.margins(y=.04)
        a.set_ylim(min(a.get_ylim()[0],-ticks[i][-1]*.03),max(a.get_ylim()[1],ticks[i][-1]*1.03))
    save(fig,'02-learning' if block==20 else '02-learning-raw')
def paired():
    fig,axs=plt.subplots(1,2,figsize=(7.05,2.94),sharey=True)
    fig.subplots_adjust(left=.125,right=.944,top=.795,bottom=.187,wspace=.28)
    fig.text(.534,.018,'Difference in time-averaged HNS (percentage points)',ha='center',va='bottom',fontsize=9.3)
    y=np.arange(5)[::-1]
    rows=[]
    for j,(a,p) in enumerate(zip(axs,['E0','E4'])):
        axes_grid(a,'x')
        title(a,['(a)  Repetition minus standard PQN','(b)  Repetition minus resampling'][j])
        a.set_xlim(-32,76);a.set_xticks([-20,0,20,40,60])
        a.set_ylim(-.49,4.55);a.set_yticks(y,labels=titles)
        a.axvline(0,c='#596570',lw=.9,ls=(0,(3.5,2)))
        for i,g in enumerate(G):
            dif=score(g,'E1')-score(g,p)
            a.scatter(dif,y[i]+np.linspace(.025,.39,5),s=8,edgecolor='#697584',facecolor='white',lw=.7,zorder=2)
            point(a,dif,y[i]-.13,blue,'D',ms=5.5)
            a.text(1.01,y[i]-.08,f'{dif.mean():+.2f}'.replace('-','−'),ha='left',va='center',transform=a.get_yaxis_transform(),color=blue,weight='bold',fontsize=8.2)
            rows.append([g,'E1 minus '+p,*dif,dif.mean(),dif.std(ddof=1),sum(dif>0)])
    fig.legend(handles=[Line2D([],[],marker='o',color='#697584',mfc='white',lw=0,ms=4,label='Paired seed'),
         Line2D([],[],marker='D',color=blue,ms=4,lw=1.05,label='Mean ± 1 SD')],loc='upper center',ncol=2,bbox_to_anchor=(.515,1.02),fontsize=8.5,handletextpad=.4)
    pd.DataFrame(rows,columns=['game','comparison',*[f'seed{s}' for s in seeds],'mean','sample_sd','positive']).to_csv(ROOT/'tables'/'paired-effects.csv',index=False)
    save(fig,'03-paired-effects')
def budgets():
    fig,(a,b)=plt.subplots(1,2,figsize=(7.05,3.02),sharey=True)
    fig.subplots_adjust(left=.109,right=.976,top=.79,bottom=.2,wspace=.13)
    legend(fig,False,1.)
    for j,(ax,metric) in enumerate([(a,'exposure'),(b,'early_exposure')]):
        title(ax,['(a)  Full training budget','(b)  First 10% of training'][j])
        axes_grid(ax,'x')
        for k,p in enumerate(pol):
            ys=arr(p,metric)
            for i,v in enumerate(ys):
                point(ax,v,4-i+(.21-.21*k),colors[k],markers[k],ms=4.4)
        ax.set_ylim(-.55,4.55);ax.set_yticks(range(5),labels=titles[::-1])
        ax.set_xlabel('Exploratory decisions (%)')
        if j==0:ax.set(xticks=[4.9,4.95,5.,5.05,5.1,5.15,5.2],xlim=(4.895,5.205))
    save(fig,'04-exploration-budget')
def duration():
    fig,axs=plt.subplots(1,2,figsize=(7.05,2.92))
    fig.subplots_adjust(left=.086,right=.989,top=.78,bottom=.192,wspace=.19)
    for i,(ax,g) in enumerate(zip(axs,['Freeway','Frostbite'])):
        title(ax,'('+chr(i+97)+')  '+g)
        axes_grid(ax)
        vals=np.stack([score(g,p) for p in laws])
        xx=np.arange(4)
        ax.set_xticks(xx,labels=[r'$\mu=1.5$',r'$\mu=2$',r'$\mu=2.5$','Fixed 3'])
        ax.set(xlim=(-.5,3.5),ylim=(0,[91,35][i]),yticks=[np.arange(0,81,20),np.arange(0,31,5)][i])
        if i==0:ax.set_ylabel('Time-averaged HNS (%)')
        for j,v in enumerate(vals):
            c=blue if j==1 else '#537587'
            ax.bar(j,v.mean(),width=.62,facecolor=mpl.colors.to_rgba(c,.18),edgecolor=c,lw=.8,zorder=2)
            point(ax,v,j,c,'D',False,4.7)
            ax.scatter(j+np.array([-.215,-.135,-.065,.115,.205]),v,s=12,facecolor='white',edgecolor=c,lw=.82,zorder=3)
            ax.text(j,[86,33][i],f'{v.mean():.2f}',va='center',ha='center',color=c,weight='bold',fontsize=9)
        ax.get_xticklabels()[1].set_color(blue)
    fig.legend(handles=[Line2D([],[],marker='o',color=muted,mfc='white',lw=0,ms=4,label='Individual seed'),
        Line2D([],[],marker='D',color=muted,ms=4,lw=1.05,label='Mean ± 1 SD'),
        Line2D([],[],marker='s',color=blue,ms=6,lw=0,label=r'Reference ($\mu=2$)')],loc='upper center',ncol=3,bbox_to_anchor=(.515,1.02),fontsize=8.4,handletextpad=.4)
    fig.text(.536,.018,'Distribution of exploratory durations',ha='center',va='bottom',fontsize=9.3)
    save(fig,'05-duration')
def outcomes():
    fig,axs=plt.subplots(1,3,figsize=(7.05,3.18),sharey=True)
    fig.subplots_adjust(left=.11,right=.98,top=.79,bottom=.165,wspace=.11)
    legend(fig,False,1.)
    summary=[]
    for j,(a,metric,t) in enumerate(zip(axs,['mean_hns','last10_hns','final_hns'],['(a)  Time average','(b)  Final 10%','(c)  Last score'])):
        title(a,t);axes_grid(a,'x')
        for k,p in enumerate(pol):
            ys=arr(p,metric)
            for i,v in enumerate(ys):
                point(a,v,4-i+.215-.215*k,colors[k],markers[k],ms=4.4)
                summary.append([G[i],p,metric,*stats(v)])
        a.set_ylim(-.6,4.6);a.set_yticks(range(5),labels=titles[::-1])
        a.set_xlim(-14,120);a.set_xticks([0,25,50,75,100])
    pd.DataFrame(summary,columns=['game','policy','metric','mean','sample_sd']).to_csv(ROOT/'tables'/'scores.csv',index=False)
    fig.text(.537,.02,'Human-normalised score (%)',ha='center',va='bottom',fontsize=9.4)
    save(fig,'06-performance')
def generate():
    atari10();learning();learning(1);paired();budgets();duration();outcomes()
if __name__=='__main__':generate()
