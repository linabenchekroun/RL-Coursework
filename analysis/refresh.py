"""Read-only refresh. No job submissions, cancellation, or training."""
import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path
import os
import pandas as pd
from pqn_analysis.histories import save
from pqn_analysis.sync import projects, inventory_group, baseline_metadata
from pqn_analysis.curves import pull

def parse_pbs(text):
    seen={}
    for line in text.splitlines():
        fields=line.split()
        if not fields or not re.fullmatch(r'\d+\.pbs-\d+',fields[0]):continue
        if len(fields)<10 or len(fields[9])!=1:raise ValueError('Unexpected qstat format')
        seen[fields[0]]=fields[9]
    if not seen:raise ValueError('PBS returned no records. Old snapshot retained.')
    return seen

def refresh(user):
    os.chdir(Path(__file__).resolve().parent)
    if user:
        if not re.fullmatch('[a-zA-Z0-9_-]+',user):raise ValueError('Invalid user')
        result=subprocess.run(['ssh','-o','StrictHostKeyChecking=yes',user+'@login.cx3.hpc.imperial.ac.uk',
                              '/opt/pbs/bin/qstat -x -u "$USER"'],capture_output=True,text=True,check=True)
        seen=parse_pbs(result.stdout)
        plan=pd.read_csv('tables/all_jobs.csv')
        ids=set(plan.job.dropna())
        records=[(k,v) for k,v in seen.items() if k in ids]
        if not records:raise ValueError('No matching PBS IDs')
        df=pd.DataFrame(records,columns=['job','pbs'])
        df['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        save(df,Path('data/records/pbs_latest.csv'))
    for family in projects:
        inventory_group(family)
        if family=='base':baseline_metadata()
        if Path('data/'+family+'_runs.csv').exists():pull(family)
    from pqn_analysis.report import inventory,status
    print(status(inventory()))
    print('Refresh finished. Run All in the notebook to audit and redraw the figures.')

if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--cx3-user',help='Optional Imperial username. SSH handles the password.')
    refresh(args.parse_args().cx3_user)
