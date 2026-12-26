"""Independent recomputation of direct test scores and planned tests from per-fit JSON."""
from design import *
import csv,itertools,math,statistics as st
from collections import Counter
def rows(name):return list(csv.DictReader((home/(name+'.csv')).open(encoding='utf-8-sig')))
def check_inputs():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    for d in data():
        assert {a for x,y in d['examples'] for a in x.split()}.isdisjoint({a for x,y in d['tests']['far'] for a in x.split()})
        assert all(int(x[0]==x[4])==y for x,y in d['examples']+sum(d['tests'].values(),[]))
        assert Counter(int(x[2])%2 for x,y in d['examples'] if y)==Counter(int(x[2])%2 for x,y in d['examples'] if not y)
        for ix in d['batches']:
            assert len(set(ix))==len(ix)==18
        for epoch in range(4):
            arr=d['batches'][epoch*4:epoch*4+4]
            assert sorted(sum([ix[6:] for ix in arr],[]))==list(range(48))
            for j,ix in enumerate(arr):assert ix[:6]==arr[j-1][11:17]
        assert len(set(d['query_support']))==6
    print('Inputs, 160 batches, label balance, separation OK')
def audit():
    check_inputs()
    scores=rows('scores');assert len(scores)==42
    dct={(a['arm'],a['split']):a for a in scores};vs={a:[] for a in arms}
    totals=Counter();valid=Counter();correct=Counter();question=Counter()
    for a in arms:
        for d in data():
            s=d['seed']
            z=json.loads((home/'data'/f'{s}-{a}.json').read_text())
            assert z['arm']==a and z['labels']==[362,425,937] and z['seed']==s
            count=0
            for w,v in enumerate(z['worlds']):
                assert len(v['grads'])==16 and (a=='F')==(v['probe']==0)
                for j,ix in enumerate(d['batches']):
                    for l,i in enumerate(ix[:6]):
                        x,b=d['examples'][i];answer=b^w
                        expected={'A':answer,'B':answer if l==d['revealed'][j] else 2,'C':2,'D':d['noise'][j][l],'E':(int(x[2])+s)%2,'F':answer}
                        assert v['shown'][j][l]==expected[a]
                for split in ['far','matched','good','bad','frozen','seen','near']:
                    idx={'seen':0,'near':16,'far':32}.get(split)
                    result=v[split] if idx==None else v['pred'][idx:idx+16]
                    targets=d['tests'].get(split,d['tests']['far'])
                    assert len(result)==len(targets)==16
                    for (x,y),t in zip(targets,result):
                        expect=int(x[0]==x[-1])^w
                        hit=int((t[1]>t[0])==expect)
                        totals[a,split]+=hit
                        valid[a,split]+=int(t[2] in (362,425))
                        correct[a,split]+=int(t[2]==(425 if expect else 362))
                        question[a,split]+=int(t[2] in (937,17607))
                        if split=='far':count+=hit
            vs[a].append(count)
    for key,row in dct.items():
        assert abs(100*totals[key]/320-float(row['accuracy']))<1e-6
        assert abs(100*correct[key]/320-float(row['exact']))<1e-6
        assert abs(100*valid[key]/320-float(row['valid']))<1e-6
    for x in rows('top_tokens'):
        q=question[x['arm'],x['split']]
        assert q==int(x['question'])+int(x['question_newline'])
        assert int(x['n'])==sum(int(x[k]) for k in ['top_A','top_B','question','question_newline','other'])
    tests=rows('contrasts')[:5];ps=[]
    for item in tests:
        x,y=item['contrast'].split('-')
        v=[p-q for p,q in zip(vs[x],vs[y])]
        assert abs(st.mean(v)*100/32-float(item['estimate']))<1e-6
        dist=Counter([0])
        for d in v:
            new=Counter()
            for k,n in dist.items():
                new[k+d]+=n;new[k-d]+=n
            dist=new
        p=sum(n for k,n in dist.items() if abs(k)>=abs(sum(v)))/1024
        assert p==float(item['p']);ps.append(p)
    for i,r in enumerate(tests):
        order=sorted(ps)
        expected=min(1,max(p*(5-j) for j,p in enumerate(order) if p<=ps[i]))
        assert expected==float(r['holm'])
    print('Verified all 42 mean accuracies, 5 paired tests, 120 fits and training labels')
if __name__=='__main__':
    if '--inputs' in sys.argv:check_inputs()
    else:audit()
