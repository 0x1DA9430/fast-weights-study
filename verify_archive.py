"""Verify the recorded data without loading any model or running training."""
import csv,hashlib,json,ast
from pathlib import Path
root=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
entries={}
for line in (root/'SHA256SUMS').read_text(encoding='utf8').splitlines():
    h,f=line.split('  ',1)
    assert f not in entries and digest(root/f)==h,f
    entries[f]=h
with (root/'UPSTREAM.tsv').open(encoding='utf8') as f:
    upstream={r['path']:r['SHA256'] for r in csv.DictReader(f,delimiter='\t')}
assert len(upstream)==12 and digest(root/'LICENSES/Hybrid-CLS-v2.txt')==upstream['LICENSE']
counts={'CSV':0,'JSON':0,'locks':0}
if not __debug__:raise SystemExit('Run without -O')
for f in entries:
    p=root/f
    if p.suffix=='.py':ast.parse(p.read_bytes(),filename=f)
    if p.suffix=='.json':
        json.loads(p.read_bytes())
        counts['JSON']+=1
    if p.suffix=='.csv':
        with p.open(encoding='utf-8-sig',newline='') as file:
            rows=csv.reader(file)
            n=len(next(rows))
            assert n>0 and all(len(row)==n for row in rows),f
        counts['CSV']+=1
    if p.suffix!='.sha256':continue
    counts['locks']+=1
    original=Path(str(p)+'.original')
    if original.exists():
        lines=original.read_bytes().splitlines(True)
        external=[s for s in lines if b'hybrid_cls_v2/' in s]
        assert len(external)==1 and external[0].decode().split()==[upstream['hybrid_cls_v2/neocortex.py'],'../../hybrid_cls_v2/neocortex.py']
        assert p.read_bytes()==b''.join(s for s in lines if s not in external)
    for line in p.read_text().splitlines():
        h,file=line.split()
        if file=='experiment.py' and p.parent.name=='factorial':
            file={'locked.sha256':'original_setup.txt','fixed.sha256':'corrected_mask.txt'}.get(p.name,file)
        assert digest(p.parent/file)==h,(f,file)
print('Verified',len(entries),'files',counts)
