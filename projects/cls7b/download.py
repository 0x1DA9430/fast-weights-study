import concurrent.futures as cf,hashlib,os,subprocess,json,time,random
from pathlib import Path
base=Path.home()/'ai/models/Qwen2.5-7B-Instruct'
hf='https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/a09a35458c702b33eeacc393d103063234e8bc28/'
ms='https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/'
meta=Path(__file__).resolve().parent/'manifest.json'
if not meta.exists():meta.write_bytes(subprocess.check_output(['curl','-fsSL','--retry','3','https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct/revision/a09a35458c702b33eeacc393d103063234e8bc28?blobs=true']))
files={f['rfilename']:f for f in json.loads(meta.read_text())['siblings'] if f['rfilename'].endswith(('.json','.safetensors','.txt')) or f['rfilename']=='LICENSE'}
os.chdir(base)
chunk=64*1024*1024
def get(item):
    n,start,end=item
    dest=Path(n+'.parts')/str(start)
    dest.parent.mkdir(exist_ok=True)
    size=end-start
    if dest.exists() and dest.stat().st_size==size:return 0
    tmp=dest.with_suffix('.tmp')
    for i in range(6):
        url=ms+n
        skip=tmp.stat().st_size if tmp.exists() else 0
        if skip>=size:skip=0
        part=tmp.with_suffix('.end') if skip else tmp
        cmd=['curl','-fsSL','--max-time','210','--speed-limit','20000','--speed-time','15','-o',str(part)]
        if n.endswith('.safetensors'):cmd+=['-r',f'{start+skip}-{end-1}']
        rc=subprocess.call(cmd+[url])
        if skip and part.exists():
            with tmp.open("ab") as out:out.write(part.read_bytes())
            part.unlink()
        if tmp.exists() and tmp.stat().st_size==size:
            tmp.rename(dest)
            return size
        time.sleep(2+i)
    raise Exception(item)
def join(n):
    d=Path(n+'.parts')
    out=Path(n+'.tmp')
    h=hashlib.sha256()
    with out.open('wb') as w:
        for a in range(0,files[n]['size'],chunk):
            t=(d/str(a)).read_bytes()
            h.update(t);w.write(t)
    if 'lfs' in files[n]:assert h.hexdigest()==files[n]['lfs']['sha256'],(n,h.hexdigest())
    out.rename(n)
    for p in d.iterdir():p.unlink()
    d.rmdir()
    print('verified',n,flush=True)
tasks=[]
for n in sorted(files,key=lambda n:files[n]['size']>chunk):
    if not n.endswith('.safetensors'):continue
    z=files[n]['size']
    if Path(n).exists() and Path(n).stat().st_size==z:continue
    tasks.extend((n,a,min(a+chunk,z)) for a in range(0,z,chunk))
t=time.time();total=0
with cf.ThreadPoolExecutor(14) as pool,cf.ThreadPoolExecutor(1) as merges:
    jobs={pool.submit(get,item):item[0] for item in tasks}
    final=[]
    for i,j in enumerate(cf.as_completed(jobs)):
        total+=j.result();name=jobs.pop(j)
        if name not in jobs.values():final.append(merges.submit(join,name))
        if i%5==0:print(f'{total/1e9:.2f} GB {total/1e6/(time.time()-t):.1f} MB/s {len(jobs)} left',flush=True)
    for j in final:j.result()
