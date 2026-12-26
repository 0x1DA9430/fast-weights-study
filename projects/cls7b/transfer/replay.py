"""Rerun from the unzipped bundle in a fresh output tree, preserving all archived results."""
import sys,shutil,os,json,hashlib,subprocess
from pathlib import Path
base=Path(__file__).resolve().parent
if len(sys.argv)!=2:sys.exit('usage: python replay.py NEW_DIRECTORY')
dest=Path(sys.argv[1]).resolve()
dest.mkdir(parents=True,exist_ok=False)
for f in base.iterdir():
    if f.is_file() and f.suffix in ['.md','.py','.json','.sha256']:shutil.copy2(f,dest/f.name)
for name in ['locked','extra','cross']:
    for line in (dest/(name+'.sha256')).read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((dest/f).read_bytes()).hexdigest()==h
os.environ.update(OMP_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1')
import run
run.out=dest/'data'
run.out.mkdir()
m,t=run.load()
for d in run.cases():run.trial(m,t,d)
import more
for d in json.loads((dest/'extra-cases.json').read_text()):more.extra(m,t,d)
import cross
for d in json.loads((dest/'cross-cases.json').read_text()):cross.run_cross(m,t,d)
for script in ['diagnose.py','audit.py']:
    subprocess.run([sys.executable,script,'--final'],cwd=dest,check=True)
print('New scores:',dest/'data/summary')
