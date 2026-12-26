from pathlib import Path
import hashlib,json,subprocess,concurrent.futures as cf
base=Path.home()/'ai/models/Qwen2.5-7B-Instruct'
small=Path(__file__).resolve().parent/'small'
small.mkdir(exist_ok=True)
files=json.loads((small.parent/'manifest.json').read_text())['siblings']
ms='https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/'
def get(task):
    n,a,b=task
    d=small/f'{n}-{a}'
    for i in range(20):
        done=d.stat().st_size if d.exists() else 0
        if done==b-a:return
        piece=small/f'part-{n}-{a}'
        piece.write_bytes(b'')
        subprocess.call(['curl','-fsL','--max-time','35','-r',f'{a+done}-{b-1}','-o',str(piece),ms+n])
        if 0<piece.stat().st_size<=b-a-done:
            with d.open('ab') as w:w.write(piece.read_bytes())
            if d.stat().st_size==b-a:return
        piece.unlink(missing_ok=True)
    raise ValueError(task)
for f in files:
    n=f['rfilename']; z=f['size']
    if n.endswith('.safetensors') or n in ('.gitattributes','README.md'):continue
    dest=base/n
    if not dest.exists():
        c=64*1024
        tasks=[(n,a,min(a+c,z)) for a in range(0,z,c)]
        with cf.ThreadPoolExecutor(6) as pool:
            for k,_ in enumerate(pool.map(get,tasks)):
                if k%10==0:print(n,k,len(tasks),flush=True)
        data=b''.join((small/f'{n}-{a}').read_bytes() for _,a,_ in tasks)
    else:data=dest.read_bytes()
    assert hashlib.sha1(f'blob {z}\0'.encode()+data).hexdigest()==f['blobId'],n
    if not dest.exists():dest.write_bytes(data)
    print('verified',n,flush=True)
