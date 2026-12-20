"""Expand extra experiments. Existing 530 configurations are excluded."""
from pathlib import Path
from itertools import product
from collections import Counter
import csv

games = 'Amidar Bowling Frostbite KungFuMaster Riverraid BattleZone DoubleDunk NameThisGame Phoenix Qbert'.split()
small = ['Asterix','SpaceInvaders','Freeway','Breakout']
rows = []

def add(family, task, seed, seeds, steps, envs, hours, gate='-'):
    tag = f'{family}_{task}_{seed}_{envs}'
    rows.append([tag,family,task,seed,seeds,steps,envs,hours,gate])
    return tag

for task in ['CartPole-v1','Acrobot-v1']:
    add('classic',task,0,10,500000,32,1)
for family,envs in [('minatar',128),('ppo',64)]:
    gate = '-'
    for game in small:
        tag = add(family, game+'-MinAtar',0,10,10000000,envs,3,gate)
        if gate=='-': gate=tag
gate = '-'
for game,seed in product(games,range(3)):
    tag=add('epsilon',game+'-v5',seed,1,50000000,128,4,gate)
    if gate=='-': gate=tag
gate='-'
for seed in range(10):
    tag=add('mlp','Craftax-Symbolic-v1',seed,1,1000000000,1024,12,gate)
    if gate=='-': gate=tag
# Reuse the 128-env PQN runs above. Use success dependencies for each new batch size.
for n in (1,4,8,16,32,64,256,512):
    gate='minatar_Asterix-MinAtar_0_128'
    for game in small:
        tag=add('sweep',game+'-MinAtar',0,10,10000000,n,6 if n<16 else 3,gate)
        if game=='Asterix': gate=tag
if __name__=='__main__':
    seen=set()
    for r in rows:
        assert r[0] not in seen and (r[-1]=='-' or r[-1] in seen)
        seen.add(r[0])
    assert len(rows)==82 and sum(r[4] for r in rows)==460
    with Path('extra.tsv').open('w') as f:
        csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
    print(Counter(r[1] for r in rows),sum(r[7] for r in rows),'maximum GPU-hours')
