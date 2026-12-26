"""Independently rescore JSON files via small integer weights. No GPU or NumPy required."""
from collections import Counter,defaultdict
from statistics import mean
from pathlib import Path
import csv,json,math,itertools
from design import check
folder=Path(__file__).resolve().parent
def read(file):
    with (folder/(file+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-8),(a,b)
def exact(differences):
    pmf=Counter({0:1})
    for a in differences:
        temp=Counter()
        for v,n in pmf.items():temp[v-a]+=n;temp[v+a]+=n
        pmf=temp
    return sum(n for v,n in pmf.items() if abs(v)>=abs(sum(differences)))/2**len(differences)
def verify(strict=True):
    check()
    trials=read('trials')
    seeds=sorted({int(r['seed']) for r in trials})
    if strict:
        assert seeds==list(range(10301,10317))
        assert len(list((folder/'data').glob('*.json')))==16
    ix={(int(r['seed']),r['split'],r['source'],r['rule'],r['q']):r for r in trials}
    assert len(ix)==len(trials)==len(seeds)*1680
    buckets=defaultdict(list);eff=[[] for i in range(6)]
    combos={'xxx':12,'xxy':4,'xyx':4,'xyy':2,'xyz':1}
    for case in json.loads((folder/'cases.json').read_text()):
        seed=case['seed']
        if seed not in seeds:continue
        z=json.loads((folder/'data'/f'{seed}.json').read_text())
        assert z['seed']==seed and z['unchanged'] and z['targets']==[362,425]
        qset=case['tests'];ex=case['examples'];labels=case['labels']
        assert len(ex)==48 and len(set(ex))==42
        assert len(qset['near'])==174 and len(qset['far'])==64
        assert set(qset['seen'])==set(ex) and not set(ex).intersection(qset['near'])
        assert set(qset['near']+ex)=={' '.join(t) for t in itertools.product(case['train_digits'],repeat=3)}
        assert set(qset['far'])=={' '.join(t) for t in itertools.product(case['test_digits'],repeat=3)}
        assert not set(case['train_digits']).intersection(case['test_digits'])
        for head in ['R','S']:
            y=list(zip(labels[head+'12'],labels[head+'13']))
            assert sorted(Counter(y).values())==[12]*4
            assert len(set(zip(ex,y)))==42
            for pos in [0,1]:
                if head=='R':
                    assert labels[head+'1'+str(pos+2)]==[int(x.split()[0]==x.split()[pos+1]) for x in ex]
                    for j in range(3):
                        assert set(Counter((x.split()[j],yy[pos]) for x,yy in zip(ex,y)).values())=={4}
                else:
                    balance=Counter()
                    for x,t in zip(ex,y):
                        a,b,c=x.split();balance[a==b,a==c,b==c]+=2*t[pos]-1
                    assert all(v==0 for v in balance.values())
        summary={}
        for name in ['R','S','base']:
            marks=Counter();acc=Counter();shape_ct=Counter();qmap={}
            start=0
            for split in ['far','near','seen']:
                for j,q in enumerate(qset[split]):
                    a,b,c=q.split()
                    tag='xyz' if len(set((a,b,c)))==3 else 'xxx' if a==b==c else 'xxy' if a==b else 'xyx' if a==c else 'xyy'
                    truth=[a==b,a==c]
                    got=[];tops=[]
                    for rr,y in zip(['12','13'],truth):
                        raw=z['baseline'] if name=='base' else z['fits'][name+rr]['pred']
                        l,r,top=raw[start+j];pred=r>l;hit=pred==y
                        row=ix[seed,split,name,rr,q]
                        assert row['gold']==('B' if y else 'A') and row['choice']==('B' if pred else 'A')
                        assert int(row['correct'])==hit and int(row['top'])==top and row['pattern']==tag
                        eq(row['logit_A'],l);eq(row['logit_B'],r)
                        assert int(row['top_correct'])==(top==(425 if y else 362))
                        got.append(pred);tops.append(top==(425 if y else 362))
                    if split!='far':continue
                    qmap[q]=(got==truth,all(tops))
                    wt=combos[tag]
                    k='agree' if truth[0]==truth[1] else 'conflict'
                    vals=dict(acc12=truth[0]==got[0],acc13=truth[1]==got[1],both=truth==got,
                          top12=tops[0],top13=tops[1],top_both=all(tops),change=got[0]!=got[1])
                    for g,w in [(tag,1),('natural',1),('macro',wt),(k,wt)]:
                        shape_ct[g]+=w
                        for m,v in vals.items():acc[g,m]+=w*v
                start+=len(qset[split])
            assert shape_ct['macro']==192 and shape_ct['conflict']==shape_ct['agree']==96
            summary[name]=acc
            for (g,m),v in acc.items():buckets[name,g,m].append(100*v/shape_ct[g])
            for i,m in enumerate(['both','top_both']):
                blocks=[all(qmap[' '.join(s)][i] for s in [(x,x,x),(x,x,y),(x,y,x),(x,y,y),(x,y,z0)])
                    for x,y,z0 in itertools.permutations(case['test_digits'],3)]
                buckets[name,'blocks',m].append(100*mean(blocks))
        for pos,(g,k,ctl) in enumerate([('macro','acc12','base'),('macro','acc12','S'),('macro','acc13','base'),
                      ('macro','acc13','S'),('conflict','both','S'),('agree','both','S')]):
            eff[pos].append(summary['R'][g,k]-summary[ctl][g,k])
    scores={(r['source'],r['group'],r['metric']):r for r in read('scores') if r['split']=='far'}
    for k,v in buckets.items():
        assert len(v)==len(seeds)
        eq(scores[k]['mean'],mean(v))
    tests=read('contrasts')
    assert len(tests)==6
    pvals=[exact(v) for v in eff];p=0
    for rank,i in enumerate(sorted(range(6),key=lambda i:pvals[i])):
        p=max(p,min(1,pvals[i]*(6-rank)))
        eq(tests[i]['raw_p'],pvals[i]);eq(tests[i]['holm_p'],p)
        eq(tests[i]['difference'],100*mean(eff[i])/(192 if i<4 else 96))
        assert int(tests[i]['wins'])==sum(x>0 for x in eff[i])
    print('Independent audit OK:',len(seeds),'seeds,',len(ix),'scored rows,',len(buckets),'summaries, 6 planned tests')
if __name__=='__main__':verify()
