"""Run every notebook cell with only raw inputs in a temporary directory.
Pass --write to publish a verified build. By default compare against the last build.
"""
from pathlib import Path
import argparse, json, os, sys, tempfile, shutil, subprocess
import nbformat as nb
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager
from jupyter_client import AsyncKernelManager

def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--write',action='store_true')
    args.add_argument('--kernel-python',default=sys.executable)
    opts=args.parse_args()
    root=Path(__file__).resolve().parent
    book='PQN_Reproduction.ipynb'
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        work=tmp/'analysis'
        (work/'tables').mkdir(parents=True)
        shutil.copy2(root/'collect.py',work)
        for sub in ['analysis/pqn_analysis','analysis/data','experiments/pilot/robustness','experiments/extension','PQN/purejaxql']:
            shutil.copytree(root.parent/sub,tmp/sub,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        n=nb.read(root/book,4)
        for cell in n.cells:
            if cell.cell_type=='code':
                cell.outputs=[]
                cell.execution_count=None
        kernel=tmp/'python3'
        kernel.mkdir()
        spec=dict(argv=[opts.kernel_python,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python 3',language='python')
        (kernel/'kernel.json').write_text(json.dumps(spec))
        km=AsyncKernelManager(kernel_name='python3',kernel_spec_manager=KernelSpecManager(kernel_dirs=[d],ensure_native_kernel=False))
        os.environ['MPLBACKEND']='Agg'
        NotebookClient(n,km=km,timeout=300,record_timing=False).execute(cwd=str(work),cleanup_kc=True)
        nb.validate(n)
        nb.write(n,work/book)
        files=sorted((work/'tables').glob('*.csv'))
        plots=list((work/'figures').glob('*.png'))
        if len(plots)<13 or len(files)<22: raise RuntimeError('Missing outputs')
        for p in plots:
            if not p.with_suffix('.pdf').read_bytes().startswith(b'%PDF-'): raise RuntimeError('Missing PDF')
        if opts.write:
            for p in [*files,*plots,*[p.with_suffix('.pdf') for p in plots],work/book]:
                shutil.copy2(p,root/p.relative_to(work))
        else:
            for folder,pattern in [('tables','*.csv'),('figures','*.png'),('figures','*.pdf')]:
                tracked={p.name for p in (root/folder).glob(pattern)}
                rebuilt={p.name for p in (work/folder).glob(pattern)}
                if tracked!=rebuilt:
                    raise RuntimeError(f'{folder} differs from fresh build: {sorted(tracked ^ rebuilt)}')
            check="""import numpy as np,pandas as pd,sys
from pathlib import Path
from PIL import Image
a,b=map(Path,sys.argv[1:3])
for name in sys.argv[3:]:
    if name=='versions.csv':continue
    def read(p):return pd.read_csv(p/'tables'/name).drop(columns=['modified_utc'],errors='ignore')
    pd.testing.assert_frame_equal(read(a),read(b),check_exact=False,rtol=1e-9,atol=1e-10)
for path in (b/'figures').glob('*.png'):
    np.testing.assert_array_equal(np.array(Image.open(a/'figures'/path.name)),np.array(Image.open(path)))"""
            subprocess.run([opts.kernel_python,'-c',check,str(root),str(work),*[p.name for p in files]],check=True)
        print('Published' if opts.write else 'Verified',len(n.cells),'cells,',len(files),'tables,',len(plots),'figure pairs')
if __name__=='__main__':main()
