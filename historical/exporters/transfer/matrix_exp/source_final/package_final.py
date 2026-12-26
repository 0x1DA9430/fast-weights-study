raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from pathlib import Path
import zipfile,hashlib
base=Path(__file__).resolve().parent
folder=Path('exports')
files={}
with zipfile.ZipFile(folder/'fw-matrix.zip') as old:
    for name in old.namelist():
        if name.startswith(('hybrid_cls_v2/','benchmarks/')) or name in ['LICENSE','run7b.py','transfer/dataset.py','transfer/run.py']:
            files[name]=old.read(name)
for path in ['plan.md','cases.json','design.py','train.py','locked.sha256']+[f'data/{i}-02.json' for i in range(9201,9211)]:
    files['transfer/matrix_exp/'+path]=(base.parent/path).read_bytes()
for p in [*base.glob('*.py'),*base.glob('*.csv'),*base.glob('*.md'),*base.glob('*.sha256'),*base.glob('data/*.json'),base/'run.log']:
    if p.name!='package_final.py':
        files['transfer/matrix_exp/source_final/'+str(p.relative_to(base))]=p.read_bytes()
files['README.md']=(base/'README.md').read_bytes()
files['results.md']=(base/'results.md').read_bytes()
files['SHA256SUMS']=''.join(f'{hashlib.sha256(v).hexdigest()}  {k}\n' for k,v in sorted(files.items())).encode()
with zipfile.ZipFile(folder/'fw-source-final.zip','w',compression=8) as z:
    for n,v in files.items():z.writestr(n,v)
(folder/'fw-source-final.md').write_bytes(files['results.md'])
