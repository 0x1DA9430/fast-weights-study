from pathlib import Path
import numpy as np, json, csv, math, hashlib
from prompts import make,shape
root=Path(__file__).resolve().parent
for line in (root/'final.sha256').read_text().splitlines():
    h,f=line.split()
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
def read(f):return json.loads(f.read_text())
def write(name,rows):
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
arms='ABCDEFG'
keys=['paired','single','auc','paired_top','single_top','question','strict']
stats=[];audit=[];raw=[]
cases=read(root.parent/'cases.json')
assert len(cases)==10
for d in cases:
    s=d['seed']
    path=f'data/{s}-02.json'
    z=read(root/path)
    ref=read(root.parent/path)
    assert z['seed']==s and z['k']==2 and z['unchanged'] and z['rows']==make(d)
    prefixes=z['prefixes']
    ab=np.array(z['labels'])
    assert len(prefixes)==11
    assert all(len(v)==(12 if k=='A' else 52) and v[-12:]==ref['prefixes']['0'] for k,v in prefixes.items())
    truth=np.array([y for q,y in d['tests']['far']])
    t=np.stack([truth,1-truth])
    assert truth.sum()==8 and t.shape==(2,16)
    seen=set(q for q,y in d['examples'])
    test=set(q for q,y in d['tests']['far'])
    for k,alphabet in [('C',d['alphabet']),('D',d['novel'])]:
        for q,b in zip(z['rows'][k],z['rows']['B']):
            assert q not in (seen|test) and b in seen and shape(q)==shape(b)
            assert set(map(int,q.split()))<=set(alphabet)
    for b in '01':
        assert prefixes['B'+b]==ref['prefixes']['2_'+b]
        assert sorted(prefixes['F'+b])==sorted(prefixes['B'+b])
    audit.append(dict(seed=s,loss_match=sum(w['loss']==r['loss'] for w,r in zip(z['worlds'],ref['worlds'])),
        B_rows_match=sum(x==y for w,r in zip(z['worlds'],ref['worlds']) for b in '01' for x,y in zip(w['pred']['B'+b],r['pred']['2_'+b])),
        elapsed=z['elapsed'],peak=z['peak']))
    for a in arms:
        vals=[]
        for k in sorted(x for x in prefixes if x.startswith(a)):
            p=np.array([w['pred'][k] for w in z['worlds']])
            assert p.shape==(2,16,3) and np.isfinite(p).all()
            v=p[:,:,1]-p[:,:,0]
            ok=(v>0)==t
            top=p[:,:,2]==ab[t]
            auc=[]
            for rev,(r,l) in enumerate(zip(v,t)):
                diff=r[l==1,None]-r[l==0]
                auc.append(np.mean((diff>0)+.5*(diff==0)))
                for i,(q,y) in enumerate(d['tests']['far']):
                    raw.append(dict(seed=s,arm=k,rev=rev,triple=q,truth='AB'[l[i]],logit_A=p[rev,i,0],logit_B=p[rev,i,1],top=repr(z['tokens'][str(int(p[rev,i,2]))])))
            vals.append([ok.all(0).mean(),ok.mean(),np.mean(auc),top.all(0).mean(),top.mean(),(p[:,:,2]==z['marks'][0]).mean(),(ok&(v!=0)).all(0).mean()])
        stats.append(dict(seed=s,arm=a,**dict(zip(keys,np.mean(vals,0)*100))))
write('per_seed',stats);write('audit',audit);write('trials',raw)
print('loss matches, B rows, seconds',sum(x['loss_match'] for x in audit),sum(x['B_rows_match'] for x in audit),sum(x['elapsed'] for x in audit))
def values(a,k):return np.array([r[k] for r in stats if r['arm']==a])
summary=[dict(arm=a,**{k:values(a,k).mean() for k in keys}) for a in arms]
write('summary',summary)
for r in summary:print(r['arm'],*[round(float(r[k]),3) for k in keys])
ix=np.random.default_rng(12017).integers(10,size=(20000,10))
rows=[]
for a,b in ['CA','CB','BA','DA','DB','EA','FA','GA','CE','CF','CG']:
    v=values(a,'paired')-values(b,'paired')
    lo,hi=np.percentile(v[ix].mean(1),[2.5,97.5])
    n=int(sum(v!=0));m=min(sum(v>0),sum(v<0))
    p=min(1,2*sum(math.comb(n,i) for i in range(m+1))/2**n)
    rows.append(dict(contrast=a+'-'+b,mean=v.mean(),lo=lo,hi=hi,wins=sum(v>0),ties=sum(v==0),losses=sum(v<0),sign_p=p if a+b=='CA' else ''))
    print(a+b,v,v.mean(),lo,hi,rows[-1]['sign_p'])
write('contrasts',rows)
