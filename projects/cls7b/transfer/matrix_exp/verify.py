"""Second implementation using integer counts and exact null distributions. Pure Python."""
import json, csv, math, statistics
from pathlib import Path
from collections import Counter,defaultdict
from design import check
root=Path(__file__).resolve().parent
def table(name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-8),(x,y)
def exact(v):
    dist=Counter({0:1})
    for i in v:
        updated=Counter()
        for x,n in dist.items():
            updated[x+i]+=n;updated[x-i]+=n
        dist=updated
    return sum(n for x,n in dist.items() if abs(x)>=abs(sum(v)))/2**len(v)
def audit(strict=True):
    check()
    cases=json.loads((root/'cases.json').read_text())
    S=table('scores');T=table('trials');C=table('contrasts')
    assert len(S)==56
    seeds=sorted({int(r['seed']) for r in T})
    if strict:
        assert seeds==list(range(9201,9211))
        assert len(list((root/'data').glob('*.json')))==60
    assert len(T)==len(seeds)*3136
    idx={(int(r['seed']),r['train'],r['test'],int(r['bank']),int(r['rev']),int(r['question'])):r for r in T}
    assert len(idx)==len(T)
    sums=defaultdict(Counter)
    lengths=[0,1,2,3,6,11];ps=lengths[1:]
    diffs=[[] for _ in range(5)]
    for c in cases:
        s=c['seed']
        if s not in seeds:continue
        far=c['tests']['far']
        assert len(far)==16
        assert {a for x,y in far for a in x.split()}.isdisjoint({a for x,y in c['examples'] for a in x.split()})
        for group in [far,c['examples']]:
            assert all(int(x[0]==x[4])==y for x,y in group)
            for i in (0,2,4):assert Counter(x[i] for x,y in group if y)==Counter(x[i] for x,y in group if not y)
        for i,ix in enumerate(c['batches']):
            assert len(set(ix))==23
            assert c['batches'][i-1 if i%4 else i+3][11:22]==ix[:11]
        cells=Counter()
        for k in lengths+['base']:
            z=json.loads((root/'data'/f'{s}-{int(k) if k!="base" else 0:02}.json').read_text())
            assert z['labels']==[362,425] and z['marks']==[937,716]
            pref=z['prefixes']
            for key,ids in pref.items():
                if key=='text':
                    assert len(ids)==132 and not set(z['labels']).intersection(ids[:-12])
                    continue
                split=key.split('_')
                n=6 if split[0]=='blank' else int(split[0])
                assert len(ids)==12+20*n
                for j in range(n):
                    triple=c['examples'][c['banks'][int(split[1])][j-n]][0]
                    digits=[15+int(q) for q in triple.split()]
                    assert ids[20*j:20*j+12]==pref['0']
                    assert ids[20*j+12:20*j+20]==[digits[0],220,digits[1],220,digits[2],589,716 if split[0]=='blank' else 937,198]
            for key in pref:
                name,*b=key.split('_'); bank=int(b[0]) if b else 0
                counter=sums[str(k),name]
                both=Counter()
                for rev in [0,1]:
                    results=z['baseline'] if k=='base' else z['worlds'][rev]['pred']
                    for i,(l,r,top) in enumerate(results[key]):
                        q=far[i][0]; ref=int((q[0]==q[-1])!=bool(rev)); pred=int(l<r)
                        ok=ref==pred; good=top==(425 if ref else 362)
                        item=idx[s,str(k),name,bank,rev,i]
                        assert item['triple']==q and item['truth']=='AB'[ref] and item['choice']=='AB'[pred]
                        assert int(item['top_id'])==top and int(item['ab_ok'])==ok and int(item['exact_ok'])==good
                        close(item['logit_A'],l);close(item['logit_B'],r)
                        word=z['tokens'][str(top)].strip()
                        counter['n']+=1;counter['ab']+=ok;counter['exact']+=good
                        counter['valid']+=top in [362,425];counter['question']+=word=='?'
                        counter['blank']+=word=='_';counter['tie']+=l==r
                        both[i]+=ok
                        if k!='base' and name.isdigit():cells[k,int(name)]+=ok*(1 if b else 2)
                counter['both']+=2*sum(h==2 for h in both.values())
        diag=sum(cells[k,k] for k in ps)
        none=sum(cells[k,0] for k in ps)
        off=sum(cells[k,m] for k in ps for m in ps if k!=m)
        d=[diag-none,sum(cells[k,1]-cells[k,0] for k in ps[1:]),
           sum(cells[k,k]-cells[k,1] for k in ps[1:]),4*diag-off,5*cells[0,0]-none]
        for arr,x in zip(diffs,d):arr.append(x)
    for r in S:
        cnt=sums[r['train'],r['test']]
        assert cnt['n']==int(r['predictions'])
        for field in ['ab','exact','valid','question','blank','tie','both']:close(r[field],100*cnt[field]/cnt['n'])
    pvals=[exact(arr) for arr in diffs]
    largest=0
    for rank,i in enumerate(sorted(range(5),key=lambda j:pvals[j])):
        largest=max(largest,min(1,pvals[i]*(5-rank)))
        close(C[i]['raw_p'],pvals[i]);close(C[i]['holm_p'],largest)
        close(C[i]['difference'],statistics.mean(diffs[i])*100/64/[5,4,4,20,5][i])
        assert int(C[i]['win'])==sum(x>0 for x in diffs[i])
    print('OK',len(seeds),'seeds,',len(T),'rows, 56 cells x 7 scores, 5 paired tests')
if __name__=='__main__':audit()
