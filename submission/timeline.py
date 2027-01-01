from pathlib import Path
import ast
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'STIXGeneral','mathtext.fontset':'stix'})
# Exercise the actual decision logic with fixed inputs and NumPy scalar arrays.
sampler = Path(__file__).resolve().parents[1]/'experiments/pilot/expanded/sampler.py'
tree=ast.parse(sampler.read_text())
tree.body=[n for n in tree.body if isinstance(n,ast.Assign) or (isinstance(n,ast.FunctionDef) and n.name=='decide')]
env={'np':np,'jnp':np}
exec(compile(tree,str(sampler),'exec'),env)
def timeline(mode):
    mem=(np.array(0),np.array(0))
    out=[]
    for t in range(1,9):
        starts=(2,4,6,8) if mode==0 else (3,)
        candidate= ('AABBBACA' if mode==0 else 'BCABBCAC')[t-1]
        if mode==0: candidate='CACBCBCC'[t-1]
        action,left,start,explore=env['decide'](mode,.1,0,mem,ord(candidate)-65,.001 if t in starts else .99,1 if mode==0 else 4)
        mem=(action,left)
        kind=0 if not explore else (2 if mode==1 and not start else 1)
        out.append(('–' if not explore else chr(int(action)+65),kind))
    assert sum(k>0 for _,k in out)==4
    return out
rows=[timeline(m) for m in (0,1,4)]
print(rows)
assert [''.join(c for c,k in r) for r in rows]==['–A–B–B–C','––AAAA––','––ABBC––']
W,H=250,90
fig=plt.figure(figsize=(W/72,H/72),facecolor='white')
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
ax.set_axis_off()
ink='#162739'
styles=[('#EBEFF3','#CAD3DD','#425364'),('#D6F0EF','#147971','#094D4C'),('#243E69','#243E69','white')]
def write(x,y,s,fs=9,align='center',color=ink,bold=False):
    ax.text(x,y,s,ha=align,va='center',fontsize=fs,color=color,fontweight='bold' if bold else 'normal')
def box(x,y,k,w,h):
    fill,edge,fg=styles[k]
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0,rounding_size=1.25',facecolor=fill,edgecolor=edge,lw=.62))
write(1,84,'Decision',8.8,'left',bold=True)
for idx in range(8):write(89+21.4*idx,84,str(idx+1),8.8)
ax.plot([1,249],[77.8,77.8],lw=.55,color='#82909E')
for row,label,y in zip(rows,[r'$\epsilon$-greedy',r'$\epsilon z$-greedy','Resampling control'],[66.4,47.7,29]):
    write(1,y-.4,label,9.25,'left')
    for j,(letter,k) in enumerate(row):
        x=89+21.4*j
        box(x,y,k,19.35,15.7)
        write(x,y-.65,letter,9.45,color=styles[k][2],bold=True)
for k,(x,lab) in enumerate([(8,'Greedy choice'),(86,'Uniform draw'),(164,'Enforced repeat')]):
    box(x,8,k,10,8.5)
    write(x+9,7.5,lab,8.55,'left')
fig.savefig('exploration-timeline.png',dpi=720,transparent=True)
