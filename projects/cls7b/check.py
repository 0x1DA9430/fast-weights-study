from pathlib import Path
import datetime,json
base=Path.home()/'ai'
path=base/'models/Qwen2.5-7B-Instruct'
print(datetime.datetime.now())
for f in json.loads((base/'projects/cls7b/manifest.json').read_text())['siblings']:
    n=f['rfilename']
    if not n.endswith(('.safetensors','.txt')) and n!='tokenizer.json':continue
    p=path/n
    if p.exists():print(n,'done',p.stat().st_size)
    else:
        files=(path/(n+'.parts')).glob('*') if n.endswith('.safetensors') else (base/'projects/cls7b/small').glob(n+'-*')
        print(n,round(100*sum(a.stat().st_size for a in files)/f['size'],1),'%')
for n in ['cls7b-tok','cls7b-weights']:
    p=base/'logs'/n
    d=p/(p/'latest').read_text().strip()
    print(n,(d/'exit.code').read_text().strip() if (d/'exit.code').exists() else 'running',(d/'output.log').read_text().splitlines()[-2:])
