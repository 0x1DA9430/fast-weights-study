import random,itertools
from pathlib import Path
import json,hashlib
tasks=['match','order','cue']
seeds=range(2201,2213)
header='Map each triple to A or B using one consistent rule.\n'
def generate(task,seed):
    rng=random.Random(seed)
    digits=rng.sample(range(10),10)
    seen,novel=digits[:6],digits[6:]
    def mix(x):return rng.sample(list(x),len(x))
    def pairset(d):
        blocks=[]
        for mid in d:
            v=mix(d)
            for a,b in zip(v[::2],v[1::2]):
                blocks.append([((a,mid,a),1),((b,mid,b),1),((a,mid,b),0),((b,mid,a),0)])
        return mix(blocks)
    def greater(d,pairs):
        blocks=[]
        for a,b in pairs:
            for mid in d:
                blocks.append([((max(a,b),mid,min(a,b)),1),((min(a,b),mid,max(a,b)),0)])
        return mix(blocks)
    def cue(d):
        return mix([[((seen[0],i,j),1),((seen[1],i,j),0)] for i in d for j in d])
    if task=='match':
        blocks=pairset(seen);tr,near,far=blocks[:12],blocks[12:16],pairset(novel)[:4]
    elif task=='order':
        pairs=mix(list(itertools.combinations(seen,2)))
        tr=greater(seen,pairs[:10])[:24]
        near=greater(seen,pairs[10:])[:8]
        far=greater(novel,list(itertools.combinations(novel,2)))[:8]
    else:
        blocks=cue(seen);tr,near,far=blocks[:24],blocks[24:32],cue(novel)[:8]
    def flat(x):return mix([[' '.join(map(str,a)),b] for block in x for a,b in block])
    train=flat(tr)
    q={'seen':flat(tr[:len(near)]),'near':flat(near),'far':flat(far)}
    ss={a for a,b in train}
    assert len(ss)==48 and sum(b for a,b in train)==24
    for group,x in q.items():
        assert len(set(a for a,b in x))==len(x)==16 and sum(b for a,b in x)==8
        assert all((a in ss)==(group=='seen') for a,b in x)
        if group=='far':assert all(set(map(int,a.split()[int(task=='cue'):])).issubset(novel) for a,b in x)
    if task=='order':assert not ({tuple(sorted(a.split()[::2])) for a,b in train}&{tuple(sorted(a.split()[::2])) for a,b in q['near']})
    if task=='match':
        from collections import Counter
        for source in [train,*q.values()]:
            for j in [0,2,4]:assert Counter(a[j] for a,b in source if b)==Counter(a[j] for a,b in source if not b)
    flip=set()
    for y in (0,1):flip.update(rng.sample([i for i,(_,b) in enumerate(train) if y==b],12))
    return dict(task=task,seed=seed,alphabet=seen,novel=novel,examples=train,shuffle=sorted(flip),tests=q)
def support(data,reverse,noisy=False):
    return header+''.join(x+' => '+'AB'[y^reverse^int(noisy and i in data['shuffle'])]+'\n' for i,(x,y) in enumerate(data['examples']))
if __name__=='__main__':
    here=Path(__file__).parent
    docs=[generate(task,seed) for seed in seeds for task in tasks]
    (here/'cases.json').write_text(json.dumps(docs,indent=1))
    for f in ('protocol.md','dataset.py','cases.json'):
        print(hashlib.sha256((here/f).read_bytes()).hexdigest(),f)
