raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from report import render,Path,raw
import hashlib,zipfile,subprocess,sys,tempfile,importlib.metadata as md,shutil
root=Path(__file__).resolve().parent
parent=root.parent
def execute(folder,cmd):
    result=subprocess.run([sys.executable]+cmd,cwd=folder,capture_output=True,text=True)
    if result.returncode:
        print(result.stdout[-1000:],result.stderr);result.check_returncode()
    return result.stdout
def redo(folder):
    for command in ['diagnose.py','audit.py']:execute(folder,[command,'--final'])
def main():
    redo(root)
    content=render()
    payload={}
    def put(name,data):payload[name]=data.encode('utf-8') if isinstance(data,str) else data
    put('fw-transfer.md',content);put('README.md',(root/'bundle-readme.md').read_bytes())
    put('environment.txt','WSL Ubuntu 24.04 / RTX 3090 Ti / SDPA / bfloat16\nPython '+sys.version+'\n'+'\n'.join(k+'=='+md.version(k) for k in ['numpy','torch','transformers','tokenizers','safetensors','huggingface_hub'])+'\n')
    for f in [parent/'run7b.py',parent/'benchmarks/reproduce_o1_kvcache.py',parent/'LICENSE',parent/'manifest.json',*(parent/'hybrid_cls_v2').glob('*.py')]:
        put(str(f.relative_to(parent)),f.read_bytes())
    for f in root.iterdir():
        if f.is_file() and f.suffix in ['.md','.py','.sha256','.json'] and f.name not in ['bundle-readme.md','package.py']:put('transfer/'+f.name,f.read_bytes())
    assert len(list(raw.glob('*.json')))==60
    for f in [*raw.glob('*.json'),*raw.glob('summary/*.csv')]:
        put('transfer/data/'+str(f.relative_to(raw)),f.read_bytes())
    for job in ['fw-transfer','fw-extra','fw-cross']:
        d=parent.parents[1]/'logs'/job
        p=d/(d/'latest').read_text().strip()
        assert (p/'exit.code').read_text().strip()=='0'
        put('logs/'+job+'.log',(p/'output.log').read_text().replace(str(Path.home()),'~'))
    put('SHA256SUMS',''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(payload.items())))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp);zpath=folder/'fw-transfer.zip'
        with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for k,v in sorted(payload.items()):z.writestr(k,v)
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None
            z.extractall(folder)
        redo(folder/'transfer')
        assert execute(folder/'transfer',['report.py']).rstrip()==content.rstrip()
        for k,v in payload.items():assert (folder/k).read_bytes()==v,k
        for f in ['fw-transfer.zip','fw-transfer.md']:shutil.copyfile(folder/f,Path.cwd()/f)
        print('Reproduced all files including',sum(k.endswith('.csv') for k in payload),'CSVs. ZIP size',zpath.stat().st_size)
if __name__=='__main__':main()
