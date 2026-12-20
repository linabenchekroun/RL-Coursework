"""Stage the original baseline scripts from pinned sources with traceable logging-only edits."""
from pathlib import Path
import hashlib, json, sys, shutil, csv, ast
root=Path(__file__).resolve().parent
j=Path(sys.argv[1]).resolve()
c=Path(sys.argv[2]).resolve()
stage=root/'vendor'
stage.mkdir(exist_ok=True)
def digest(s):return hashlib.sha256(s).hexdigest()
specs={}
def stage_ql(name,folder,filename,config,metric):
    base=j/'baselines'/folder
    file=base/(filename+'.py')
    text=file.read_text()
    if folder=='QLearning':
        # Retain one scalar at every update. Baselines normally discard these after logging.
        start=text.index('            return runner_state, ',text.index('def make_train('))
        line=text[start:].splitlines()[0]
        assert line.strip() in ['return runner_state, None','return runner_state, metrics'],line
        text=text[:start]+f'            return runner_state, metrics["{metric}"]'+text[start+len(line):]
    elif folder=='MAPPO':
        assert text.count('jax.experimental.io_callback(callback, None, metric)')==1
        expr='jnp.nanmean(jnp.where(metric["returned_episode"][:,:,0],metric["returned_won_episode"][:,:,0],jnp.nan))' if 'smax' in name else 'metric["returned_episode_returns"][-1,:].mean()'
        text=text.replace('jax.experimental.io_callback(callback, None, metric)','metric = '+expr)
        text=text.replace('return {"runner_state": runner_state}', 'return {"runner_state": runner_state, "metrics": metric}')
    else:
        text=text.replace('from jaxmarl.viz.overcooked_visualizer import OvercookedVisualizer','')
        text=text.replace('jax.debug.callback(callback, metric)','')
        text=text.replace('return runner_state, metric','return runner_state, metric["returned_episode_returns"]')
    ast.parse(text)
    (stage/(name+'.py')).write_text(text)
    conf=base/'config'/(config+'.yaml')
    shutil.copyfile(conf,stage/(name+'.yaml'))
    specs[name]=dict(source=str(file.relative_to(j)),config=str(conf.relative_to(j)),metric=metric,
        source_sha256=digest(file.read_bytes()),adapted_sha256=digest(text.encode()),config_sha256=digest(conf.read_bytes()))
for alg in ['qmix','vdn']:
    stage_ql('smax_'+alg,'QLearning',alg+'_rnn','alg/ql_rnn_smax','test_returned_won_episode')
for alg in ['pqn_vdn','iql','vdn']:
    stage_ql('cook_'+alg,'QLearning',alg+'_cnn_overcooked','alg/'+('pqn_vdn' if alg=='pqn_vdn' else 'ql')+'_cnn_overcooked','test_returned_episode_returns')
stage_ql('hanabi_pqn','QLearning','pqn_vdn_ff','alg/pqn_vdn_ff_hanabi','test_returned_episode_returns')
stage_ql('smax_mappo','MAPPO','mappo_rnn_smax','mappo_homogenous_rnn_smax','training_win_rate')
stage_ql('hanabi_mappo','MAPPO','mappo_ff_hanabi','mappo_homogenous_ff_hanabi','training_return')
stage_ql('cook_ippo','IPPO','ippo_cnn_overcooked','ippo_cnn_overcooked','training_return')
for src in ['wrappers.py','logz/batch_logging.py','LICENSE']:
    dst=stage/src
    dst.parent.mkdir(exist_ok=True)
    shutil.copyfile(c/src,dst)
shutil.copyfile(j/'LICENSE',stage/'JaxMARL_LICENSE')
code=(c/'ppo_rnn.py').read_text()
# Recover the published argparse defaults without invoking training.
before,defaults=code.split('if __name__ == "__main__":')
defaults=defaults.split('    args, rest_args =')[0]
text=before+'def defaults():'+defaults+'    return {k.upper():v for k,v in vars(parser.parse_args([])).items()}\n'
ast.parse(text)
(stage/'craft_ppo.py').write_text(text)
specs['craft_ppo']=dict(source='ppo_rnn.py',metric='training_return',source_sha256=digest(code.encode()),adapted_sha256=digest(text.encode()))
manifest=root/'sources.json'
summary=json.dumps(specs,indent=2,sort_keys=True)
if manifest.exists() and manifest.read_text()!=summary: raise ValueError('Source mismatch')
manifest.write_text(summary)
maps='2s3z 3s_vs_5z 3s5z_vs_3s6z 5m_vs_6m 10m_vs_11m 3s5z 6h_vs_8z smacv2_5_units smacv2_10_units'.split()
layouts='cramped_room asymm_advantages coord_ring forced_coord'.split()
rows=[]
for alg in specs:
    suite=alg.split('_')[0]
    tasks,steps,size,hours=dict(smax=(maps,10**7,5,18),cook=(layouts,5*10**6,5,12),
        hanabi=(['two_player'],10**10,1,72),craft=(['Craftax-Symbolic-v1'],10**9,1,12))[suite]
    gate='-'
    for task in tasks:
        for seed in range(0,10,size):
            name=f'{alg}_{task}_{seed}'
            rows.append([name,alg,task,seed,size,steps,hours,gate])
            if gate=='-':gate=name
assert len(rows)==116 and sum(r[4] for r in rows)==460
with open(root/'main.tsv','w') as f:csv.writer(f,delimiter='\t',lineterminator='\n').writerows(rows)
print(len(rows),'groups prepared')
