from pathlib import Path
import itertools, random, json, sys, hashlib
from collections import Counter
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
seeds=list(range(10301,10317))
arms=['R12','R13','S12','S13']
def pair(x):return (int(x[0]==x[2]),int(x[0]==x[4]))
def pattern(x):
    x,y,z=x.split()
    return 'xxx' if x==y==z else 'xxy' if x==y else 'xyx' if x==z else 'xyy' if y==z else 'xyz'
def allx(digits):return [' '.join(t) for t in itertools.product(digits,repeat=3)]
def one(s):
    r=random.Random(s)
    digits=r.sample(list('0123456789'),10)
    old,new=digits[:6],digits[6:]
    def cycles():
        p=r.sample(old,6)
        return [[(p[i],p[(i+k)%6]) for i in range(6)] for k in r.sample(range(1,6),2)]
    same=[' '.join([x]*3) for x in old]
    front=[f'{x} {x} {y}' for g in cycles() for x,y in g]
    outer=[f'{x} {y} {x}' for g in cycles() for x,y in g]
    last=[f'{x} {y} {y}' for x,y in cycles()[0]]
    p=r.sample(old,6)
    u,v=r.sample(range(1,6),2)
    diff=[f'{p[i]} {p[(i+u)%6]} {p[(i+v)%6]}' for i in range(6)]
    # Permute paired labels, keeping equal marginals within each shape and
    # keeping the duplicate xxx examples consistent. Each label pair occurs 12 times.
    examples=same+same+front+outer+last+diff
    pairs=list(itertools.product(range(2),repeat=2))
    def noisy(a,b):return r.sample([q for q in pairs for _ in range(a if q[0]==q[1] else b)],2*(a+b))
    noise=noisy(2,1)*2+noisy(3,3)+noisy(3,3)+noisy(1,2)+noisy(1,2)
    labels={key:[(pair(x) if key[0]=='R' else noise[i])[int(key[-1])-2] for i,x in enumerate(examples)] for key in arms}
    assert len(set(examples))==42 and len(examples)==48
    assert Counter(map(pair,examples))==Counter(noise)==Counter({q:12 for q in pairs})
    for key,y in labels.items():
        assert sum(y)==24 and len(set(zip(examples,y)))==42
        if key[0]=='R':
            for k in (0,2,4):
                assert Counter(x[k] for x,t in zip(examples,y) if t)==Counter(x[k] for x,t in zip(examples,y) if not t)
        else:
            for shape in ('xxx','xxy','xyx','xyy','xyz'):
                assert sum(2*t-1 for x,t in zip(examples,y) if pattern(x)==shape)==0
    blocks=[]
    for epoch in range(4):
        ix=r.sample(range(48),48)
        blocks.extend(ix[i:i+12] for i in range(0,48,12))
    near=[x for x in allx(old) if x not in examples]
    assert len(near)==174
    return dict(seed=s,train_digits=old,test_digits=new,examples=examples,labels=labels,
                batches=blocks,order=r.sample(arms,4),tests=dict(far=allx(new),near=near,seen=sorted(set(examples))))
def data():return [one(s) for s in seeds]
def check():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h,f
    assert data()==json.loads((home/'cases.json').read_text())
if __name__=='__main__':(home/'cases.json').write_text(json.dumps(data()))
