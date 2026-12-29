"""Stage one independent PBS directory per trial. Never submits jobs."""
from pathlib import Path
import argparse, hashlib, json, shutil
p=argparse.ArgumentParser()
p.add_argument('destination',type=Path)
p.add_argument('--arm',type=int,choices=(4,5),required=True)
args=p.parse_args()
src=Path(__file__).resolve().parent
args.destination.mkdir(parents=True,exist_ok=False)
for game in ('Amidar-v5','Qbert-v5'):
    for seed in range(3,8):
        job=args.destination/f'{game}_s{seed}_E{args.arm}'
        job.mkdir()
        for file in ('run.py','sampler.py','adapter.py','check.py','control.pbs','SHA256SUMS'):
            shutil.copy2(src/file,job/file)
        for line in (job/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split()
            if hashlib.sha256((job/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(name)
        print(f'(cd {job.name} && qsub -v GAME={game},SEED={seed},ARM={args.arm} control.pbs)')
