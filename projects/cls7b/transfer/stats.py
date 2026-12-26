from dataset import *
import collections,csv,itertools,math,statistics as st,sys
import numpy as np
data_root=Path(__file__).resolve().parent
raw=data_root/'data' if (data_root/'data').is_dir() else data_root.parents[2]/'outputs/cls-transfer'
summary=raw/'summary'
summary.mkdir(exist_ok=True)
cases=json.loads((data_root/'cases.json').read_text())
for line in (data_root/'locked.sha256').read_text().splitlines():
    h,f=line.split()
    assert hashlib.sha256((data_root/f).read_bytes()).hexdigest()==h
arms=['base','init','random','fw','full','retained','cls']
groups=['seen','near','far']
def save(name,rows):
    if not rows:return
    with (summary/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def avg(xs):return float(np.mean(list(xs)))
def boot(v):
    x=np.array(list(v),dtype=float)
    idx=np.random.default_rng(13007).integers(len(x),size=(20000,len(x)))
    l,h=np.quantile(x[idx].mean(1),[.025,.975])
    return [round(k,5) for k in (x.mean(),l,h)]
def signflip(v):
    v=list(v)
    n=len(v);observed=sum(v)
    return sum(sum(a*b for a,b in zip(v,signs))>=observed-1e-10 for signs in itertools.product([-1,1],repeat=n))/(2**n)
def holm(rows):
    running=0
    for i,r in enumerate(sorted(rows,key=lambda r:r['p'])):
        running=max(running,min(1,(len(rows)-i)*r['p']))
        r['holm_p']=running
def collect(d,doc,conditions):
    task,seed=d['task'],d['seed']
    ab=doc['labels']
    rows=[];units=[]
    for g,group in enumerate(groups):
        q=d['tests'][group]
        for arm in conditions:
            slots=[]
            for j,(x,target) in enumerate(q):
                pair=[]
                for rev in (0,1):
                    a,b,top=doc['worlds'][rev]['pred'][arm][16*g+j]
                    y=target^rev
                    guess=int(b>a)
                    pair.append(dict(task=task,seed=seed,split=group,method=arm,triple=x,world=rev,
                       target='AB'[y],choice='AB'[guess],hit=int(guess==y),top_id=top,
                       exact=int(top==ab[y]),valid=int(top in ab),tie=int(a==b),
                       logit_a=a,logit_b=b,margin=(2*y-1)*(b-a)))
                rows+=pair
                slots.append(pair)
            both=sum(all(k['hit'] for k in r) for r in slots)
            neither=sum(not any(k['hit'] for k in r) for r in slots)
            flat=[k for r in slots for k in r]
            units.append(dict(task=task,split=group,method=arm,seed=seed,
                hits=sum(k['hit'] for k in flat),n=len(flat),accuracy=100*avg(k['hit'] for k in flat),
                both_hits=both,both_pct=100*both/len(q),both_wrong=neither,unchanged=len(q)-both-neither,
                exact_pct=100*avg(k['exact'] for k in flat),valid_pct=100*avg(k['valid'] for k in flat),
                ties=sum(k['tie'] for k in flat),margin=avg(k['margin'] for k in flat)))
    return rows,units

def aggregate(units,conditions):
    reports=[]
    for task in tasks:
        for g in groups:
            for arm in conditions:
                arr=[r for r in units if r['task']==task and r['split']==g and r['method']==arm]
                if not arr:continue
                acc,l,h=boot(r['accuracy'] for r in arr);m,ml,mh=boot(r['margin'] for r in arr)
                reports.append(dict(task=task,split=g,method=arm,seeds=len(arr),hits=sum(r['hits'] for r in arr),n=sum(r['n'] for r in arr),
                  accuracy=acc,lo=l,hi=h,both=sum(r['both_hits'] for r in arr),both_wrong=sum(r['both_wrong'] for r in arr),
                  same=sum(r['unchanged'] for r in arr),exact_pct=avg(r['exact_pct'] for r in arr),valid_pct=avg(r['valid_pct'] for r in arr),
                  ties=sum(r['ties'] for r in arr),margin=m,margin_lo=ml,margin_hi=mh))
    return reports
def main():
    trials=[];units=[];fits=[]
    for d in cases:
        t,s=d['task'],d['seed']
        assert generate(t,s)==d
        p=raw/f'{t}-{s}.json'
        if not p.exists():continue
        doc=json.loads(p.read_text());assert doc['unchanged'] and doc['task']==t and doc['seed']==s
        for i,w in enumerate(doc['worlds']):
            f=w['fit'];pre=w['pred']['cls'][32];ref=f['reference']
            assert all(len(w['pred'][a])==48 for a in arms)
            fits.append(dict(task=t,seed=s,reverse=i,kept_all=f['kept'],shed=f['shed'],flag=f['flag'],tokens=f['tokens'],
                peak_GiB=doc['peak'],adapt_s=f['adapt_s'],bad_steps=w['control']['stats']['ttt_steps_run'],
                official_ab=(pre[1]>pre[0])==(ref[1]>ref[0]),official_top=pre[2]==ref[2],**f['stats']))
        tr,un=collect(d,doc,arms);trials+=tr;units+=un
    table=aggregate(units,arms)
    save('trials',trials);save('clusters',units);save('fits',fits);save('scores',table)
    print('N fits',len(fits),'official A/B, top',sum(i['official_ab'] for i in fits),sum(i['official_top'] for i in fits))
    for t in tasks:
        for g in groups:
            rows=[r for r in table if r['task']==t and r['split']==g]
            if rows:print(t,g,rows[0]['seeds'],{r['method']:round(r['accuracy'],2) for r in rows})
    if len(fits)!=72:
        assert '--final' not in sys.argv
        return
    tests=[]
    def vector(t,g,a):return np.array([r['accuracy'] for r in units if r['method']==a and r['task']==t and r['split']==g])
    for t in tasks[:2]:
        x=vector(t,'far','fw')
        for arm in ['chance','init','random']:
            diff=x-(50 if arm=='chance' else vector(t,'far',arm))
            mean,lo,hi=boot(diff)
            tests.append(dict(task=t,comparison='fw - '+arm,diff_pp=mean,lo=lo,hi=hi,p=signflip(diff)))
    holm(tests);save('tests',tests)
    print(tests)
    assert len(units)==756 and len(trials)==24192
    assert all(r['accuracy']==50 for r in units if r['method']=='base')
    for t in tasks:
        r=next(z for z in table if z['task']==t and z['split']=='far' and z['method']=='fw')
        print(r)
if __name__=='__main__':main()
