"""Additional descriptive checks for the Atari pilot. Rebuilt by analyse.py."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def diagnostics(games, methods, curves, phases, group, write, out, colors):
    # The two wider windows and leave-one-out checks are post hoc.
    checks = []
    for game in games:
        for mode in methods[1:]:
            for label, width in [('training', None), ('last_20pct', 244),
                                 ('last_10pct', 122), ('final', 1)]:
                if width is None:
                    delta = group(game, mode, 'auc') - group(game, 'E0', 'auc')
                else:
                    delta = np.array([
                        (curves[game, mode, s] - curves[game, 'E0', s])[-width:].mean()
                        for s in range(3)])
                checks.append(dict(game=game, mode=mode, window=label,
                                   **{f'seed{s}': v for s, v in enumerate(delta)},
                                   mean=delta.mean(), sample_sd=delta.std(ddof=1),
                                   **{f'omit_seed{s}': np.delete(delta, s).mean()
                                      for s in range(3)}))
    write('sensitivity', checks)

    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(left=.15, right=.96, top=.83, bottom=.15, hspace=.73, wspace=.47)
    fig.text(.035,.94,'Does the combined policy improve on original PQN?',
             size=17, weight='bold')
    fig.text(.035,.895,'E3 minus E0 in human-normalised percentage points. Positive values favour E3.')
    ink = ['#19766c','#b3521b','#4565a2']
    legend = [Line2D([],[],color=c,marker='o',ls='',label=f'Seed {i}') for i,c in enumerate(ink)]
    legend.append(Line2D([],[],color='#172c42',marker='D',ls='',label='Mean'))
    fig.legend(handles=legend, loc='upper right', bbox_to_anchor=(.97,.926),
               frameon=False, ncol=4, columnspacing=1, handletextpad=.2)
    for j, game in enumerate(games):
        a = ax[0,j]
        a.set_title(game.split('-')[0],loc='left',weight='bold')
        records = [r for r in checks if r['game']==game and r['mode']=='E3']
        a.axvline(0,color='#8091a0',lw=1)
        for i,r in enumerate(records):
            for s in range(3):
                a.scatter(r[f'seed{s}'],i+(s-1)*.17,color=ink[s],s=35)
            a.scatter(r['mean'],i,marker='D',facecolor='none',edgecolor='#172c42',s=90,lw=1.6)
        a.set_yticks(range(4), ['Training average','Last 20%','Last 10%','Final score'])
        a.set_ylim(3.5,-.5)
        a.set_xlim(-7.5,14)
        a.grid(axis='x',alpha=.22)
    a,b = ax[1]
    a.set_title('When coordination can act',loc='left',weight='bold')
    for i,phase in enumerate(['decay','floor']):
        for m,mode in enumerate(['E2','E3']):
            v = 100*np.mean([r['multi_start'] for r in phases
                             if r['mode']==mode and r['phase']==phase])
            y=i+(m-.5)*.35
            a.barh(y,v,height=.26,color=colors[m+2])
            a.text(v+2,y,f'{v:.3f}%' if v<1 else f'{v:.1f}%',va='center',fontsize=9)
    a.set_yticks([-.175,.175,.825,1.175],['Decay   E2','E3','After decay   E2','E3'])
    a.set_ylim(1.5,-.5)
    a.set_xlim(0,122)
    a.set_xticks([0,25,50,75,100])
    a.set_xlabel('Parallel steps with ≥2 starts (%)')
    b.set_title('Observation diversity',loc='left',weight='bold')
    for j,g in enumerate(games):
        for m,mode in enumerate(methods):
            vals=group(g,mode,'distinct_snapshots')
            y=j+(m-1.5)*.19
            b.scatter(vals,[y]*3,s=22,color=colors[m],alpha=.55)
            b.scatter(vals.mean(),y,marker='|',s=120,color=colors[m],lw=2.5)
    b.set_yticks([0,1],['Amidar','Qbert'])
    b.set_ylim(1.88,-.55)
    b.set_xlabel('Distinct snapshots out of 9,760')
    b.grid(axis='x',alpha=.25)
    b.legend(handles=[Line2D([],[],color=c,marker='o',ls='',label=m)
                      for m,c in zip(methods,colors)],loc='lower right',
             ncol=4,frameon=False,fontsize=8,handletextpad=.1,columnspacing=.8)
    fig.text(.035,.055,'The 10% and 20% windows are exploratory. Coordination rates average both games. Snapshot counts are a proxy for diversity.',size=9)
    for ext in ('png','pdf'):
        fig.savefig(out/f'atari_checks.{ext}',dpi=175)
    plt.close(fig)
