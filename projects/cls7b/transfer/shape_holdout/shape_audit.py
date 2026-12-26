"""Second implementation of the primary scoring and paired significance tests."""
import math,csv,itertools,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
root=Path(__file__).resolve().parent
tags=['xxx','xxy','xyx','xyy','xyz']
def classify(q):
    a,b,c=q.split()
    if len(set([a,b,c]))==1:return tags[0]
    if len(set([a,b,c]))==3:return tags[-1]
    return tags[1] if a==b else tags[2] if a==c else tags[3]
def parse(file):
    with (root/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def near(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-8),(a,b)
def nullp(d):
    counts=Counter({0:1})
    for delta in d:
        z=Counter()
        for v,n in counts.items():z[v+delta]+=n;z[v-delta]+=n
        counts=z
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(d)))/2**len(d)
def check_design(case):
    ex=case['examples'];old,new=case['train_digits'],case['test_digits']
    assert len(old)==6 and len(new)==4 and set(old+new)==set('0123456789')
    for split,digits in [('old',old),('far',new)]:
        qs=case['tests'][split]
        assert len(qs)==len(digits)**3 and set(qs)=={' '.join(t) for t in itertools.product(digits,repeat=3)}
    assert len(ex)==48 and len(set(ex))==42
    assert Counter(map(classify,ex))==Counter(dict(zip(tags,[12,12,12,6,6])))
    assert set(ex)<=set(case['tests']['old'])
    for epoch in range(4):
        bs=case['batches'][4*epoch:4*epoch+4]
        assert all(len(b)==12 for b in bs) and sorted(sum(bs,[]))==list(range(48))
    for k,g in enumerate(['full']+tags):
        for r in (0,1):
            ix=case['indices'][g][r]
            seq=[ex[i] for i in ix]
            expected={x for x in ex if classify(x)!=g}
            assert set(seq)==expected and len(seq)==48
            assert len(expected)==[42,36,30,30,36,36][k]
            counts=Counter();noise=Counter()
            for j,(q,x) in enumerate(zip(ex,seq)):
                if classify(q)!=g:assert q==x
                pred=int(x.split()[0]==x.split()[r+1])
                assert pred==int(q.split()[0]==q.split()[r+1])
                for pos,digit in enumerate(x.split()):counts[pos,digit,pred]+=1
                if k:noise[classify(x)]+=2*case['noise'][r][ix[j]]-1
            assert len(counts)==36 and set(counts.values())=={4}
            assert all(z==0 for z in noise.values())
            if k:
                assert len(set((ex[i],case['noise'][r][i]) for i in ix))==len(expected)
def audit(strict=True):
    for line in (root/'locked.sha256').read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h
    tr=parse('trials')
    pairs={(int(r['seed']),r['mode'],r['omit'],r['split'],r['question']):r for r in tr}
    seeds=sorted(set(int(r['seed']) for r in tr))
    assert len(pairs)==len(tr)==len(seeds)*3360
    if strict:
        assert seeds==list(range(11401,11413)) and len(list((root/'data').glob('*.json')))==12
    store=defaultdict(list)
    diffs=[[] for _ in range(8)]
    for d in json.loads((root/'cases.json').read_text()):
        check_design(d)
        s=d['seed']
        if s not in seeds:continue
        raw=json.loads((root/'data'/f'{s}.json').read_text())
        assert raw['seed']==s and raw['unchanged'] and raw['targets']==[362,425]
        assert set(raw['fits'])==set(d['order']) and len(raw['fits'])==22
        rates={}
        for scheme,omit in [('base','none'),('R','full')]+list(itertools.product(['R','S'],tags)):
            data=[raw['baseline'] if scheme=='base' else raw['fits'][scheme+pos+'_'+omit]['pred'] for pos in ('12','13')]
            values=Counter();sizes=Counter()
            for j,q in enumerate(d['tests']['far']+d['tests']['old']):
                a,b,c=q.split()
                truth=('B' if a==b else 'A')+('B' if a==c else 'A')
                pat=classify(q);part='old' if j>=64 else 'far'
                entry=pairs[s,scheme,omit,part,q]
                assert entry['shape']==pat and entry['gold']==truth
                top='';op=''
                for predictions,p in zip(data,['12','13']):
                    u,v,t=predictions[j]
                    near(u,entry['A'+p]);near(v,entry['B'+p]);near(t,entry['top'+p])
                    top+={362:'A',425:'B'}.get(t,'?')
                    op+='A' if u>=v else 'B'
                assert op==entry['answer'] and int(entry['both'])==(op==truth)
                assert int(entry['both_exact'])==(top==truth)
                sizes[part,pat]+=1
                for metric,flag in [('both',op==truth),('both_exact',top==truth),('acc12',op[0]==truth[0]),
                         ('acc13',op[1]==truth[1]),('change',op[0]!=op[1]),('exact12',top[0]==truth[0]),('exact13',top[1]==truth[1])]:
                    values[part,pat,metric]+=flag
            for (part,pat,m),v in values.items():
                size=sizes[part,pat]
                store[part,scheme,omit,pat,m].append(100*v/size)
                if part=='far' and m=='both' and (omit=='full' or omit==pat):
                    # Every individual shape rate on new digits is an integer multiple of 1/24.
                    assert 24%size==0
                    rates['F' if omit=='full' else scheme,pat]=v*(24//size)
        loss=[rates['F',g]-rates['R',g] for g in tags]
        gain=[rates['R',g]-rates['S',g] for g in tags]
        for i,v in enumerate([sum(loss),sum(gain)]+loss+[sum(gain[1:3])]):diffs[i].append(v)
    matrix=parse('matrix')
    assert len(matrix)==120
    for row in matrix:
        for m in ['both','both_exact','acc12','acc13','change','exact12','exact13']:
            vals=store[row['split'],row['mode'],row['omit'],row['shape'],m]
            assert len(vals)==len(seeds)
            near(row[m],mean(vals))
    for row in parse('scores'):
        part,mode,g=row['split'],row['mode'],row['group']
        for metric in ['both','acc12','acc13','both_exact']:
            def f(tag):
                def avg(ty,om,pat=tag):return mean(store[part,ty,om,pat,metric])
                if mode=='full':return avg('R','full')
                if mode=='hold':return avg('R',tag)
                if mode=='base':return avg('base','none')
                if mode=='noise':return avg('S',tag)
                return mean(avg('R','full' if mode=='full_kept' else tag,t) for t in tags if t!=tag)
            if g in tags:result=f(g)
            else:
                codes={'equal':[1]*5,'conflict':[0,1,1,0,0],'agree':[1,0,0,1,1],'pair_balanced':[2,2,2,1,1],'natural':[1,3,3,3,6]}[g]
                result=sum(k*f(t) for t,k in zip(tags,codes))/sum(codes)
            near(row[metric],result)
    tests=parse('tests')
    assert len(tests)==8
    p=[nullp(ds) for ds in diffs];mx=0
    for j,i in enumerate(sorted(range(8),key=lambda i:p[i])):
        mx=max(mx,min(1,p[i]*(8-j)))
        near(tests[i]['raw_p'],p[i]);near(tests[i]['holm_p'],mx)
        near(tests[i]['difference'],mean(diffs[i])*100/[120,120,24,24,24,24,24,48][i])
    print('Independent audit OK:',len(seeds),'seeds,',len(pairs),'pairs,',len(store),'cell metrics, 8 exact tests')
if __name__=='__main__':audit()
