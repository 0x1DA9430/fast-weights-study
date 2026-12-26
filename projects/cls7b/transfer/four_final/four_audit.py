"""Verify design, raw logs, paired endpoints and exact p values with stdlib alone."""
from pathlib import Path
import itertools as it, csv, json, hashlib, math
from collections import Counter
home=Path(__file__).resolve().parent
def read(p):return json.loads((home/p).read_text())
def table(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def shape(x):
    acc=[]
    for l in x.replace(' ',''):
        if l not in acc:acc.append(l)
    return ''.join('abcd'[acc.index(l)] for l in x.replace(' ',''))
def verify():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,p=line.split();assert hashlib.sha256((home/p).read_bytes()).hexdigest()==h
    cases=read('cases.json');h=read('rules.json')
    p=sorted(set(shape(''.join(row)) for row in it.product('1234',repeat=4)))
    assert p==h['patterns'] and len(p)==15
    eq=[[int(t[i]==t[j]) for t in p] for i,j in it.combinations(range(4),2)]
    fs={''.join(str((mask>>(a+2*b))&1) for a,b in zip(x,y)) for x in eq for y in eq for mask in range(16)}
    assert fs==set(h['candidates']) and len(fs)==124
    assert [c['seed'] for c in cases]==list(range(12501,12509))
    critical={'aaba','abaa'}
    by={(int(r['seed']),r['arm'],r['split']):r for r in table('by_seed')}
    sums=Counter();den=Counter();swap={(int(r['seed']),r['arm'],r['x']):r for r in table('swap')}
    contrasts={'gain':[],'gap':[]}
    for c in cases:
        s=c['seed'];doc=read(f'data/{s}.json')
        assert doc['unchanged'] and doc['seed']==s and doc['targets']==[362,425]
        assert set(doc['fits'])=={'W12','W13','D12','D13'}
        tr,te=c['train_digits'],c['test_digits']
        assert len(tr)==6 and len(te)==4 and len(set(tr+te))==10
        q=c['query']
        assert set(q['far'])=={' '.join(row) for row in it.product(te,repeat=4)}
        assert set(q['old'])=={' '.join(row) for row in it.product(tr,repeat=4) if shape(''.join(row)) in critical}
        qs=q['far']+q['old']+q['train'];ids=dict(zip(qs,doc['query_ids']))
        assert len(ids)==len(set(map(tuple,ids.values())))==len(doc['baseline'])==370
        assert all(len(row)==21 for row in ids.values())
        assert all(len(v)==256 for v in doc['instruct'])
        assert len(c['batches'])==16 and all(len(b)==12 for b in c['batches'])
        for j in range(0,16,4):assert sorted(sum(c['batches'][j:j+4],[]))==list(range(48))
        W,D=c['rows']['W'],c['rows']['D']
        assert W[:42]==D[:42] and all(x[:-1]==y[:-1] and x[-1]!=y[-1] for x,y in zip(W[42:],D[42:]))
        assert len(set(W+D))==54 and set(W+D)==set(q['train'])
        assert all(shape(x)==('abcb' if s%2 else 'abcc') for x in W[42:]) and all(shape(x)=='abca' for x in D[42:])
        def gold(x):return (x[0]==x[2],x[0]==x[4])
        for arm,rows in [('W',W),('D',D)]:
            tags=Counter(map(shape,rows))
            assert len(tags)==8 and set(tags.values())=={6} and not (set(tags)&(critical|{'abba'}))
            assert all(set(x.split())<=set(tr) for x in rows)
            assert Counter(map(gold,rows))==Counter({k:12 for k in it.product([False,True],repeat=2)})
            for i in [1,2]:
                name=arm+'1'+str(i+1);fit=doc['fits'][name]
                assert len(fit['norm'])==112 and max(fit['norm'])<=0.146 and len(fit['pred'])==370
                assert all(len(fit[z])==16 and all(map(math.isfinite,fit[z])) for z in ['correct','loss','grads'])
                assert doc['train_ids'][name]==[ids[x] for x in rows]
                lab=c['labels'][str(i+1)]
                assert lab==[gold(x)[i-1] for x in rows]
                for j in range(4):assert set(Counter((x.split()[j],y) for x,y in zip(rows,lab)).values())=={4}
                tar=''.join('1' if t[0]==t[i] else '0' for t in p)
                alt=''.join('1' if t[0] in [t[i],t[3]] else '0' for t in p)
                fit_set={f for f in fs if all(f[p.index(t)]==tar[p.index(t)] for t in tags)}
                assert fit_set==({tar} if arm=='D' else {tar,alt})
        cnt={}
        for arm in ['W','D','base','explicit']:
            raw=doc['instruct'] if arm=='explicit' else [doc['baseline']]*2 if arm=='base' else [doc['fits'][arm+r]['pred'] for r in ('12','13')]
            answers={x:(a[1]>a[0],b[1]>b[0]) for x,a,b in zip(qs,*raw)}
            top={x:(a[2],b[2]) for x,a,b in zip(qs,*raw)}
            sub={'novel':[x for x in q['far'] if x[0]==x[-1] and sum(gold(x))==1],
                 'matched':[x for x in q['far'] if x[-1] not in x[:5] and sum(gold(x))==1],'all':q['far']}
            sub.update({pat:[x for x in q['far'] if shape(x)==pat] for pat in p})
            if arm!='explicit':sub['old']=q['old']
            if arm in c['rows']:sub['train']=c['rows'][arm]
            for split,xs in sub.items():
                good=sum(answers[x]==gold(x) for x in xs)
                n=len(xs);r=by[s,arm,split]
                assert good==int(r['both']) and n==int(r['n'])
                assert sum(top[x]==tuple([362,425][int(y)] for y in gold(x)) for x in xs)==int(r['top_both'])
                for i in range(2):assert int(r['R1'+str(i+2)])==sum(answers[x][i]==gold(x)[i] for x in xs)
                for a,b in it.product('AB',repeat=2):assert int(r[a+b])==sum(answers[x]==(a=='B',b=='B') for x in xs)
                cnt[arm,split]=good;sums[arm,split]+=good;den[arm,split]+=n
            for x in sub['novel']+sub['matched']:
                if x[0]!=x[2]:continue
                y=x[0:2]+x[4:6]+x[2:4]+x[6]
                rr=swap[s,arm,x]
                assert y==rr['y'] and gold(y)==(False,True)
                assert int(rr['all_four'])==(answers[x]==gold(x) and answers[y]==gold(y))
                assert int(rr['same'])==(answers[x]==answers[y])
        contrasts['gain'].append(2*(cnt['D','novel']-cnt['W','novel']))
        contrasts['gap'].append(cnt['D','matched']-2*cnt['D','novel'])
    for r in table('scores'):
        k=(r['arm'],r['split'])
        assert sums[k]==int(r['hits']) and den[k]==int(r['n']) and math.isclose(100*sums[k]/den[k],float(r['both']))
    tests=table('tests')
    for r in tests:
        v=contrasts[r['test']]
        assert math.isclose(float(r['mean']),100*sum(v)/(48*8),abs_tol=1e-10)
        sim=[abs(sum(z if mask&(1<<i) else -z for i,z in enumerate(v))) for mask in range(256)]
        assert float(r['p'])==sum(z>=abs(sum(v)) for z in sim)/256
    a,b=sorted(tests,key=lambda r:float(r['p']))
    assert float(a['holm'])==min(1,2*float(a['p'])) and float(b['holm'])==max(float(a['holm']),float(b['p']))
    print('Checked 8 seeds, 32 fits, design, 124 functions, raw decisions, swaps, exact tests.')
if __name__=='__main__':verify()
