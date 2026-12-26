from pathlib import Path
import itertools, random, json, sys, hashlib
from collections import Counter
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
seeds=list(range(11401,11413))
shapes=['xxx','xxy','xyx','xyy','xyz']
arms=[a+rule+'_'+g for g in ['full']+shapes for a in (['R'] if g=='full' else ['R','S']) for rule in ['12','13']]
def make(d,name):
    arm,g=name.split('_')
    ri=int(arm[2])-2
    ex=d['examples']
    ix=d['indices'][g][ri]
    x=[ex[i] for i in ix]
    y=[(pair(q)[ri] if arm[0]=='R' else d['noise'][ri][i]) for i,q in zip(ix,x)]
    return x,y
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
    examples=same+same+front+outer+last+diff
    assert len(examples)==48 and len(set(examples))==42
    assert Counter(map(pair,examples))==Counter({q:12 for q in itertools.product(range(2),repeat=2)})
    # Masks operate only on the source indices. Rows with identical labels
    # replace omitted rows. Unaffected inputs never move.
    indices={'full':[list(range(48)) for _ in range(2)]}
    rng=random.Random(71111+s)
    for g in shapes:
        removed=[i for i,q in enumerate(examples) if pattern(q)==g]
        indices[g]=[]
        for ri in [0,1]:
            y0=pair(examples[removed[0]])[ri]
            donor=[i for i,q in enumerate(examples) if pattern(q)!=g and pair(q)[ri]==y0]
            # For AA omissions we only duplicate the other AA form.
            if g in ('xyy','xyz'):donor=[i for i in donor if pair(examples[i])==(0,0)]
            assert len(donor)==len(removed)
            rng.shuffle(donor)
            assign=dict(zip(removed,donor))
            indices[g].append([assign.get(i,i) for i in range(48)])
    noise=[]
    for ri in range(2):
        def perm():return rng.sample([0]*3+[1]*3,6)
        noise.append(perm()*2+sum([perm() for j in range(6)],[]))
    blocks=[]
    for epoch in range(4):
        ix=r.sample(range(48),48)
        blocks.extend(ix[i:i+12] for i in range(0,48,12))
    d=dict(seed=s,train_digits=old,test_digits=new,examples=examples,
           indices=indices,noise=noise,batches=blocks,order=r.sample(arms,len(arms)),
           tests=dict(far=allx(new),old=allx(old)))
    for name in arms:
        x,y=make(d,name)
        arm,g=name.split('_')
        ri=int(arm[2])-2
        assert len(x)==len(y)==48 and sum(y)==24 and len(set(zip(x,y)))==len(set(x))
        assert set(map(pattern,x))==set(shapes)-{g}
        assert set(x)=={q for q in examples if pattern(q)!=g}
        assert all(q==x[i] for i,q in enumerate(examples) if pattern(q)!=g)
        if arm[0]=='R':
            assert y==[pair(q)[ri] for q in examples]
            for j in (0,2,4):
                assert Counter(q[j] for q,v in zip(x,y) if v)==Counter(q[j] for q,v in zip(x,y) if not v)
        else:
            for ptn in shapes:assert sum(2*v-1 for q,v in zip(x,y) if pattern(q)==ptn)==0
    return d
def data():return [one(s) for s in seeds]
def check():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h,f
    assert data()==json.loads((home/'cases.json').read_text())
if __name__=='__main__':(home/'cases.json').write_text(json.dumps(data()))
