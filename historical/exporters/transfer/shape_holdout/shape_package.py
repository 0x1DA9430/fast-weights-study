raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
"""Local packaging step. Recalculate tables in a fresh extraction and compare bytes."""
import zipfile,tempfile,hashlib,importlib.metadata as md,sys,subprocess,shutil
from pathlib import Path
from shape_score import home,run as score
from shape_audit import audit
from diagnostics import analyze
from shape_plot import render
from shape_report import build
def package():
    score(True)
    analyze()
    audit()
    render()
    report=build()
    root=home.parents[1]
    files={'fw-shape.md':report.encode()}
    for img in ['fw-shape.png']:files[img]=(home/img).read_bytes()
    sources=[(home,g) for g in ['*.py','*.md','*.sha256','*.csv','cases.json','data/*.json']]
    sources.extend([(home.parent,'dataset.py'),(home.parent,'run.py')])
    sources.extend([(root,g) for g in ['run7b.py','LICENSE','manifest.json','hybrid_cls_v2/*.py','benchmarks/reproduce_o1_kvcache.py']])
    for folder,pattern in sources:
        for path in sorted(folder.glob(pattern)):files[str(path.relative_to(root))]=path.read_bytes()
    files['versions.txt']=('\n'.join(k+'=='+md.version(k) for k in ['numpy','transformers','tokenizers','torch','safetensors','matplotlib','pillow'])+'\n'+sys.version).encode()
    logs=home.parents[3]/'logs'/'fw-shape'
    run=logs/(logs/'latest').read_text().strip()
    assert (run/'exit.code').read_text().strip()=='0'
    saved=[]
    for d in sorted(logs.glob('20*')):
        if not (d/'exit.code').exists():continue
        lines=(d/'output.log').read_text().replace(str(Path.home()),'~')
        saved.extend(x.split()[1] for x in lines.splitlines() if x.startswith('verified '))
        files['logs/'+d.name+'.txt']=(lines+'\nexit='+ (d/'exit.code').read_text()).encode()
    assert sorted(saved)==sorted(p.name for p in (home/'data').glob('*.json'))
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as dst:
        tmp=Path(dst)
        pack=tmp/'fw-shape.zip'
        with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():z.writestr(k,v)
        with zipfile.ZipFile(pack) as z:
            assert z.testzip() is None
            z.extractall(tmp)
        wd=tmp/'transfer/shape_holdout'
        for prog,args in [('shape_score.py',['--final']),('diagnostics.py',[]),('shape_audit.py',[])]:
            subprocess.run([sys.executable,prog,*args],cwd=wd,check=True,stdout=subprocess.DEVNULL)
        for k,v in files.items():assert (tmp/k).read_bytes()==v,k
        subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=tmp,check=True)
        for x in ['fw-shape.md','fw-shape.png',pack.name]:
            out=Path.cwd()/x
            shutil.copyfile(tmp/x,out)
            assert out.read_bytes()==(tmp/x).read_bytes()
        print('Verified',len(files),'members and output copies',pack.stat().st_size,'bytes')
if __name__=='__main__':package()
