"""Recalculate the leave-one-shape-out matrices without the model."""
from design import *
import csv, functools
import numpy as np
from collections import defaultdict
from statistics import mean

def save(name,rows):
    with (home/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
def read(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
@functools.cache
def sample(n):
    return np.random.default_rng(41247).integers(n,size=(20000,n))
def stats(values):
    a=np.asarray(values,dtype=float)
    assert a.ndim==1 and np.isfinite(a).all()
    lo,hi=np.percentile(a[sample(len(a))].mean(axis=1),[2.5,97.5])
    return float(a.mean()),float(lo),float(hi)

def check_seed(d,z):
    assert z['unchanged'] and d['seed']==z['seed'] and list(z['fits'])==d['order']
    assert z['targets']==[362,425] and len(z['baseline'])==280
    for ids,rows in [(z['train_ids'],d['examples']),(z['query_ids'],sum(d['tests'].values(),[]))]:
        assert len(ids)==len(rows)
        for raw,x in zip(ids,rows):
            assert raw==[2227,1817,23725,311,362,476,425,1667,825,12966,5912,624,int(x[0])+15,220,int(x[2])+15,220,int(x[4])+15,589]
    assert set(d['train_digits']).isdisjoint(d['test_digits'])
    for i in range(4):assert sorted(sum(d['batches'][4*i:4*i+4],[]))==list(range(48))
    assert all(len(row)==12 for row in d['batches'])
    for name,w in z['fits'].items():
        assert len(w['loss'])==len(w['correct'])==len(w['grads'])==16
        assert len(w['pred'])==280 and len(w['norm'])==112 and max(w['norm'])<=.14551
        x,y=make(d,name)
        assert sum(y)==24 and all(pattern(q)!=name.split('_')[1] for q in x)
        assert np.isfinite(np.asarray(w['pred'])).all()
        if name[0]=='R':
            assert y==full_labels(d,name)
            for j in [0,2,4]:assert Counter(t[j] for t,v in zip(x,y) if v)==Counter(t[j] for t,v in zip(x,y) if not v)
def full_labels(d,name):return [pair(x)[int(name[2])-2] for x in d['examples']]

def evaluate(d,z):
    check_seed(d,z)
    s=d['seed'];results=[];trials=[];fits=[]
    for name,w in z['fits'].items():
        x,y=make(d,name)
        hits=[int((b>a)==truth) for truth,(a,b,_) in zip(y,[w['pred'][64+d['tests']['old'].index(q)] for q in x])]
        fits.append(dict(seed=s,model=name,unique=len(set(x)),fit_accuracy=100*mean(hits),
          first_online=100*sum(w['correct'][:4])/48,last_online=100*sum(w['correct'][-4:])/48,
          first_loss=mean(w['loss'][:4]),last_loss=mean(w['loss'][-4:]),clamps=w['clamps'],
          norm=mean(w['norm']),gradient=mean(w['grads']),seconds=w['seconds'],peak=z['peak']))
    for mode,fold in [('base','none'),('R','full')]+list(itertools.product(['R','S'],shapes)):
        raw=[z['baseline'] if mode=='base' else z['fits'][mode+pos+'_'+fold]['pred'] for pos in ('12','13')]
        start=0
        for split,qs in d['tests'].items():
            bins=defaultdict(list)
            for j,q in enumerate(qs):
                truth=pair(q);g=pattern(q)
                vals=[rows[start+j] for rows in raw]
                ab=[int(b>a) for a,b,top in vals];tops=[top for _,_,top in vals]
                ok=[v==label for v,label in zip(ab,truth)]
                topok=[v==z['targets'][label] for v,label in zip(tops,truth)]
                text=lambda answers:''.join('AB'[b] for b in answers)
                ans=text(ab)
                trials.append(dict(seed=s,mode=mode,omit=fold,split=split,shape=g,question=q,gold=text(truth),
                       answer=ans,A12=vals[0][0],B12=vals[0][1],top12=tops[0],A13=vals[1][0],B13=vals[1][1],
                       top13=tops[1],both=int(all(ok)),both_exact=int(all(topok))))
                bins[g].append([ok[0],ok[1],all(ok),topok[0],topok[1],all(topok),ab[0]!=ab[1],
                                not any(ok),mean(top in z['targets'] for top in tops),mean(a==b for a,b,t in vals),
                                *[ans==p for p in ['AA','AB','BA','BB']]])
            for g in shapes:
                a=np.array(bins[g],dtype=float).mean(axis=0)*100
                results.append(dict(seed=s,mode=mode,omit=fold,split=split,shape=g,n=len(bins[g]),
                    **dict(zip(metrics,a))))
            start+=len(qs)
    return results,trials,fits
metrics=['acc12','acc13','both','exact12','exact13','both_exact','change','both_wrong','valid','ties','AA','AB','BA','BB']
group_weights=dict(equal=[.2]*5,conflict=[0,.5,.5,0,0],agree=[1/3,0,0,1/3,1/3],
                   pair_balanced=[.25,.25,.25,.125,.125],natural=[4/64,12/64,12/64,12/64,24/64])

def rollup(units,done):
    lookup={(r['seed'],r['mode'],r['omit'],r['split'],r['shape']):r for r in units}
    combined=[]
    for s in done:
        for split in ['far','old']:
            for mode in ['full','hold','noise','base','kept','full_kept']:
                def get(g,m):
                    val=lambda a,f:lookup[s,a,f,split,g][m]
                    if mode=='full':return val('R','full')
                    if mode=='hold':return val('R',g)
                    if mode=='noise':return val('S',g)
                    if mode=='base':return val('base','none')
                    # For experiment omitting g, compare performance on its remaining four shapes.
                    return mean(lookup[s,'R',g if mode=='kept' else 'full',split,u][m] for u in shapes if u!=g)
                for i,g in enumerate(shapes):
                    combined.append(dict(seed=s,split=split,mode=mode,group=g,**{m:get(g,m) for m in metrics}))
                for tag,ws in group_weights.items():
                    if split=='old' and tag=='natural':continue
                    combined.append(dict(seed=s,split=split,mode=mode,group=tag,
                        **{m:sum(w*get(g,m) for g,w in zip(shapes,ws)) for m in metrics}))
    return combined

def summarize(rows,keys):
    bins=defaultdict(list)
    for r in rows:bins[tuple(r[k] for k in keys)].append(r)
    output=[]
    for idx,values in bins.items():
        results=dict(zip(keys,idx));results['n_seeds']=len(values)
        for m in metrics:
            seq=[r[m] for r in values]
            if m in ['acc12','acc13','both','both_exact']:
                results[m],results[m+'_lo'],results[m+'_hi']=stats(seq)
            else:results[m]=mean(seq)
        output.append(results)
    return output

def compare(combined,done):
    v={(r['seed'],r['mode'],r['group']):r for r in combined if r['split']=='far'}
    tests=[('full','hold','equal'),('hold','noise','equal')]+[('full','hold',g) for g in shapes]+[('hold','noise','conflict')]
    signs=np.array(list(itertools.product([-1,1],repeat=len(done))),dtype=float)
    pairs=[];rows=[]
    for a,b,g in tests:
        key=f'{a}-{b}_{g}'
        x,y=[np.array([v[s,t,g]['both'] for s in done]) for t in [a,b]]
        delta=x-y
        value,lo,hi=stats(delta)
        p=float(np.mean(abs(signs@delta)>=abs(delta.sum())-1e-8))
        rows.append(dict(test=key,left=x.mean(),right=y.mean(),difference=value,lo=lo,hi=hi,
            positive=sum(delta>1e-8),tie=sum(abs(delta)<=1e-8),negative=sum(delta< -1e-8),raw_p=p,holm_p=None))
        for s,u,w,d in zip(done,x,y,delta):pairs.append(dict(seed=s,test=key,left=u,right=w,difference=d))
    prev=0
    for i,r in enumerate(sorted(rows,key=lambda t:t['raw_p'])):
        prev=max(prev,min(1,r['raw_p']*(8-i)))
        r['holm_p']=prev
    return rows,pairs

def run(final=True):
    check();done=[];units=[];trials=[];fits=[]
    for d in data():
        path=home/'data'/f"{d['seed']}.json"
        if not path.exists():
            assert not final,path
            continue
        done.append(d['seed'])
        for target,vals in zip((units,trials,fits),evaluate(d,json.loads(path.read_text()))):target.extend(vals)
    assert done
    if final:assert done==seeds
    combined=rollup(units,done)
    scores=summarize(combined,['split','mode','group'])
    matrix=summarize(units,['split','mode','omit','shape'])
    tests,paired=compare(combined,done)
    for name,r in [('trials',trials),('fits',fits),('cells',units),('clusters',combined),('matrix',matrix),
                   ('scores',scores),('tests',tests),('paired',paired)]:save(name,r)
    print(len(done),'seeds',len(fits),'fits',len(trials),'paired items, peak',max(r['peak'] for r in fits),'GiB')
    if final:
        for r in tests:print(r['test'],round(r['difference'],2),r['holm_p'])
    return scores,tests
if __name__=='__main__':run('--final' in sys.argv)
