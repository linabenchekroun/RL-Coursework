"""Pull selected logged metrics only. Never store credentials or absolute HPC paths."""
import os,json,re,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
import pandas as pd
from .histories import project, host,save
entity=project.split('/')[0]
projects={'base':project.split('/')[1], **{k:'pqn_repro_'+k for k in ['sm','an','al','cr','a57']}}
def query(q,variables=None):
    for i in range(3):
        try:
            res=requests.post(host+'/graphql',json={'query':q,'variables':variables or {}},timeout=65)
            res.raise_for_status()
            result=res.json()
            if result.get('errors'):raise ValueError(str(result['errors'])[:220])
            return result['data']
        except (requests.RequestException,ValueError):
            if i==2:raise
            time.sleep(2**i)
def inventory_group(family):
    name=projects[family]
    query_text='query($e:String!,$p:String!,$c:String){project(entityName:$e,name:$p){runs(first:100,after:$c){pageInfo{hasNextPage endCursor} edges{cursor node{name createdAt state config summaryMetrics}}}}}'
    rows=[]; cursor=None
    while True:
        obj=query(query_text,dict(e=entity,p=name,c=cursor))['project']
        if obj is None:
            print(name,'unavailable');return
        chunk=obj['runs']
        for edge in chunk['edges']:
            run=edge['node']
            c={k:v['value'] for k,v in json.loads(run['config']).items() if 'value' in v}
            s=json.loads(run['summaryMetrics'] or '{}')
            folder=c.get('SAVE_PATH') or ''
            match=re.search(r'/run_(\d+)/',folder)
            out=dict(family=family,run_id=run['name'],created=run['createdAt'],state=run['state'],
                     row=match.group(1) if match else '',retry='diagnostic_l40s_15' in folder or 'retry_l40s_01' in folder)
            for k in 'ENV_NAME MAP_NAME SEED TOTAL_TIMESTEPS TOTAL_TIMESTEPS_DECAY NUM_ENVS NUM_STEPS NORM_TYPE NORM_INPUT LAMBDA TEST_ENVS TEST_INTERVAL TEST_NUM_STEPS EPS_TEST'.split():out[k]=c.get(k)
            out.update({k:v for k,v in s.items() if k in ['env_step','env_frame','_runtime','returned_episode_returns','returned_won_episode','update_steps'] or k.startswith('test/')})
            rows.append(out)
        if not chunk['pageInfo']['hasNextPage']:break
        cursor=chunk['edges'][-1]['cursor']
    if not rows:return
    d=pd.DataFrame(rows)
    dest=Path('data')/f'{family}_runs.csv'
    if dest.exists() and not set(pd.read_csv(dest).run_id)<=set(d.run_id):raise RuntimeError('Incomplete refresh')
    save(d,dest)
    print(name,d.state.value_counts().to_dict(),list(d.filter(regex='test/').columns))
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(inventory_group,projects))

def baseline_metadata():
    """Read actual W&B configurations for new runs. Keep only relative save paths."""
    previous=pd.read_csv('data/records/metadata.csv')
    new=pd.read_csv('data/base_runs.csv')
    records=[]
    for r in new.itertuples():
        if r.run_id in set(previous.run_id): continue
        node=query('query($e:String!,$p:String!,$id:String!){project(entityName:$e,name:$p){run(name:$id){config displayName}}}',dict(e=entity,p=projects['base'],id=r.run_id))['project']['run']
        c={k:v['value'] for k,v in json.loads(node['config']).items() if k in previous.columns}
        if 'SAVE_PATH' in c:c['SAVE_PATH']='./models/'+str(c['SAVE_PATH']).split('/models/')[-1]
        records.append(dict(c,run_id=r.run_id,run_name=node['displayName'],status=r.state))
    if records:previous=pd.concat([previous,pd.DataFrame(records)],ignore_index=True)
    previous['status']=previous.run_id.map(new.set_index('run_id').state).fillna(previous.status)
    save(previous,Path('data/records/metadata.csv'))
if __name__=='__main__':baseline_metadata()
