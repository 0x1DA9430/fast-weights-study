from pathlib import Path
import sys,itertools,json,hashlib,random
from collections import Counter
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
seeds=list(range(12501,12509))
names=['W12','W13','D12','D13']
header='Map each quadruple to A or B using one consistent rule.\n'
direct=['Compare the first digit with the '+pos+' digit. Answer B if these two digits are equal, and A if they are different.\n' for pos in ('second','third')]
common=['aaaa','aaab','aabb','aabc','abab','abac','abbb']
main=['aaba','abaa']
matched=['aabc','abac']
def pattern(x):
    s=x.replace(' ','')
    symbols=dict(zip(dict.fromkeys(s),'abcd'))
    return ''.join(symbols[v] for v in s)
patterns=sorted(set(pattern(''.join(t)) for t in itertools.product('abcd',repeat=4)))
def gold(q,k):
    s=q.replace(' ','')
    return int(s[0]==s[k-1])
def gen(s):
    rng=random.Random(s)
    ds=rng.sample(list('0123456789'),10);seen,novel=ds[:6],ds[6:]
    def block(tag):
        digits=rng.sample(seen,6)
        delta=rng.sample(range(6),3)
        return [' '.join(digits[(i+delta['abc'.index(t)])%6] for t in tag) for i in range(6)]
    shared=sum([block(g) for g in common],[])
    weak='abcb' if s%2 else 'abcc'
    ex=block(weak)
    x={'W':shared+ex,'D':shared+[q[:6]+q[0] for q in ex]}
    labels={str(k):[gold(q,k) for q in x['W']] for k in (2,3)}
    batches=[]
    for i in range(4):
        ix=rng.sample(range(48),48)
        batches.extend(ix[j:j+12] for j in range(0,48,12))
    allq=lambda symbols:[' '.join(t) for t in itertools.product(symbols,repeat=4)]
    query=dict(far=allq(novel),old=[q for q in allq(seen) if pattern(q) in main],
               train=shared+ex+x['D'][42:])
    assert list(map(len,query.values()))==[256,60,54]
    assert len(set(sum(query.values(),[])))==370
    for arm in ['W','D']:
        assert len(set(x[arm]))==48
        assert set(map(pattern,x[arm]))==set(common+[weak if arm=='W' else 'abca'])
        assert not set(map(pattern,x[arm])).intersection(main+['abba'])
        for k in (2,3):
            y=labels[str(k)]
            assert y==[gold(q,k) for q in x[arm]] and sum(y)==24
            for j in (0,2,4,6):
                assert Counter(q[j] for q,t in zip(x[arm],y) if t)==Counter(q[j] for q,t in zip(x[arm],y) if not t)
    assert set(Counter(zip(*labels.values())).values())=={12}
    assert all(p[:-1]==q[:-1] for p,q in zip(x['W'],x['D']))
    return dict(seed=s,train_digits=seen,test_digits=novel,variant=weak,rows=x,labels=labels,
                batches=batches,order=rng.sample(names,4),query=query)
def data():return [gen(s) for s in seeds]
def hypotheses():
    # Enumerate all Boolean truth tables of two distinct pairwise equality predicates.
    pairs=list(itertools.combinations(range(4),2));h=set()
    for (a,b),(c,d) in itertools.combinations(pairs,2):
        for table in itertools.product((0,1),repeat=4):
            h.add(''.join(str(table[2*int(p[a]==p[b])+int(p[c]==p[d])]) for p in patterns))
    assert len(h)==124 and len(patterns)==15
    output=[]
    for g in ['abcb','abcc','abca']:
        train=common+[g]
        for k in [2,3]:
            truth=''.join(str(gold(p,k)) for p in patterns)
            alt=''.join(str(int(gold(p,k) or gold(p,4))) for p in patterns)
            fit=sorted(s for s in h if all(u==v for u,v,p in zip(s,truth,patterns) if p in train))
            assert set(fit)==({truth} if g=='abca' else {truth,alt})
            output.append(dict(last=g,rule=k,truth=truth,alternate=alt,fits=fit))
    return dict(patterns=patterns,candidates=sorted(h),fit=output)
def check():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    assert data()==json.loads((home/'cases.json').read_text())
    assert hypotheses()==json.loads((home/'rules.json').read_text())
if __name__=='__main__':
    (home/'cases.json').write_text(json.dumps(data()))
    (home/'rules.json').write_text(json.dumps(hypotheses(),indent=1))
