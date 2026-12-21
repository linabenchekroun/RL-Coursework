"""Cache logged values. Require a complete update grid before analysing a curve."""
from .sync import query, entity, projects, Path, pd, json, ThreadPoolExecutor, save
import numpy as np
from .histories import test,norm
import hashlib
win='test/returned_won_episode'
def get(family,rid,keys,n):
    q="""query data($e:String!,$p:String!,$id:String!,$s:[JSONString!]!){
    project(entityName:$e,name:$p){run(name:$id){sampledHistory(specs:$s)}}}"""
    specs=[json.dumps(dict(keys=['_step','env_step']+keys,samples=8500,minStep=i,maxStep=i+8000)) for i in range(0,n+1,8000)]
    result=query(q,dict(e=entity,p=projects[family],id=rid,s=specs))
    return pd.DataFrame([v for page in result['project']['run']['sampledHistory'] for v in page]).drop_duplicates().sort_values('env_step')
def retrieve(r):
    family=r['family']; rid=r['run_id']
    sm=family=='sm'
    path=Path('data/raw' if family=='base' else 'data/series')/(rid+'.csv')
    if path.exists():return
    path.parent.mkdir(exist_ok=True)
    k=int(r['NUM_ENVS']*r['NUM_STEPS'])
    n=int(r['TOTAL_TIMESTEPS']//k)
    keys=[win] if sm else ['env_frame',test,norm]
    if family=='cr':keys=['returned_episode_returns']
    if family=='base':keys+=['returned_episode_returns','_runtime']
    d=get(family,rid,keys,n)
    if not np.array_equal(d.env_step,np.arange(1,n+1)*k) or not np.isfinite(d[keys]).all().all():
        raise ValueError((len(d),n,d.env_step.min(),d.env_step.max()))
    metric=win if sm else 'returned_episode_returns' if family=='cr' else test
    if not np.isclose(d[metric].iloc[-1],r[metric]):raise ValueError('endpoint mismatch')
    d=d.assign(run_id=rid,game=r['MAP_NAME' if sm else 'ENV_NAME'],seed=r['SEED'],training_budget=r['TOTAL_TIMESTEPS'])
    save(d,path)
    path.with_suffix('.sha256').write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    print(family,rid,len(d),flush=True)
def pull(family):
    records=pd.read_csv('data/'+family+'_runs.csv').query('state=="finished"').to_dict('records')
    def attempt(r):
        try:retrieve(r)
        except Exception as e:print(r['run_id'],type(e).__name__,str(e)[:150],flush=True)
    with ThreadPoolExecutor(4) as pool:list(pool.map(attempt,records))
if __name__=='__main__':
    for family in projects:
        if Path('data/'+family+'_runs.csv').exists():pull(family)
