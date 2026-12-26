from design import *
import csv, itertools, collections, random, math
import numpy as np
dest=home/'data'
R=20000
def save(name,rows):
    if not rows:return
    with (home/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def bootmat(n):return np.random.default_rng(1812).integers(n,size=(R,n))
def stats(v):
    v=np.asarray(v,dtype=float)
    lo,hi=np.percentile(v[bootmat(len(v))].mean(1),[2.5,97.5])
    return [float(w) for w in [v.mean(),lo,hi]]
def check():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    assert data()==json.loads((home/'cases.json').read_text())
def record(d,z):
    s,k=d['seed'],z['k']; ab=z['labels']
    assert s==z['seed'] and z['unchanged'] and len(z['worlds'])==2
    assert set(d['novel']).isdisjoint(d['alphabet'])
    assert all(set(map(int,x.split())).issubset(d['novel']) for x,y in d['tests']['far'])
    assert len(z['baseline'])==48 and len(z['batches'])==16
    expected=[];rng=random.Random(791+s)
    for e in range(4):
        perm=rng.sample(range(48),48);rows=[perm[i:i+12] for i in range(0,48,12)]
        expected.extend([rows[j-1][:11]+rows[j] for j in range(4)])
    assert expected==z['batches'] and all(len(set(i))==23 for i in expected)
    trials=[];units=[];fits=[]
    for rev,w in enumerate(z['worlds']):
        assert len(w['norm'])==112 and max(w['norm'])<=.14551
        assert len(w['pred'])==48 and (w['probe']>0)==(k!=0)
        assert len(w['loss'])==len(w['correct'])==len(w['grads'])==16
        if k==0:assert w['matched']==w['pred'][32:] and w['frozen']==z['baseline'][32:]
        if k==11:assert w['matched']==w['full']
        fits.append(dict(seed=s,k=k,world=rev,steps=len(w['grads']),tokens=16*23*20,probe=w['probe'],clamps=w['clamps'],norm=np.mean(w['norm']),first_loss=np.mean(w['loss'][:4]),last_loss=np.mean(w['loss'][-4:]),first_acc=sum(w['correct'][:4])/48*100,last_acc=sum(w['correct'][-4:])/48*100,gradient=np.mean(w['grads']),peak=z['peak']))
    for j,g in enumerate(['seen','near','far','matched','full','frozen']):
        q=d['tests'][g if j<3 else 'far']
        hits=[];exact=[];bias=[];aucs=[];margin=[];valid=[];ties=[];loss=[];ctr=[]
        for rev,w in enumerate(z['worlds']):
            vals=w['pred'][16*j:16*j+16] if j<3 else w[g]
            assert len(vals)==16
            # Secondary calibration uses only the seen set, never a far test label.
            cut=np.mean([r-l for l,r,_ in w['pred'][:16]])
            flags=[];pos=[];neg=[]
            for i,((x,y),(l,r,top)) in enumerate(zip(q,vals)):
                truth=y^rev;guess=int(r>l)
                trials.append(dict(seed=s,k=k,world=rev,split=g,question=i,triple=x,target='AB'[truth],choice='AB'[guess],logit_A=l,logit_B=r,top=top))
                flags.append(guess==truth);exact.append(top==ab[truth]);valid.append(top in ab);bias.append(guess==0);ties.append(r==l)
                v=(r-l)*(2*truth-1)
                margin.append(v);loss.append(np.logaddexp(0,-v))
                u=(r-l-cut)*(2*truth-1);ctr.append(float(u>0)+.5*float(u==0))
                (pos if truth else neg).append(r-l)
            hits.append(flags);aucs.append(np.mean([(v>b)+.5*(v==b) for v in pos for b in neg]))
        units.append(dict(seed=s,k=k,split=g,accuracy=100*np.mean(hits),both=int(np.logical_and(*hits).sum()),exact=100*np.mean(exact),valid=100*np.mean(valid),auc=100*np.mean(aucs),pctA=100*np.mean(bias),ties=sum(ties),margin=np.mean(margin),logloss=np.mean(loss),trueB=np.mean(hits[0])*100,trueA=np.mean(hits[1])*100,centered=100*np.mean(ctr) if j<3 else ''))
    return trials,units,fits

def aggregate(units,fits):
    scores=[]
    for k in range(12):
        for g in ['seen','near','far','matched','full','frozen']:
            rows=[r for r in units if r['split']==g and r['k']==k]
            if not rows:continue
            rec=dict(k=k,split=g,n=len(rows),both=sum(r['both'] for r in rows),ties=sum(r['ties'] for r in rows))
            for col in ['accuracy','exact','valid','auc','pctA','margin','logloss','trueB','trueA','centered']:
                if rows[0][col]=='':rec[col]=rec[col+'_lo']=rec[col+'_hi']='';continue
                rec[col],rec[col+'_lo'],rec[col+'_hi']=stats([r[col] for r in rows])
            for field in ['first_acc','last_acc','first_loss','last_loss','norm','gradient','clamps']:
                rec[field]=np.mean([r[field] for r in fits if r['k']==k])
            scores.append(rec)
    return scores
def matrices(units,seeds):
    lookup={(r['seed'],r['k'],r['split']):r for r in units}
    def mat(split,key='accuracy'):return np.array([[lookup[s,k,split][key] for k in range(12)] for s in seeds],dtype=float)
    return mat

def stepfit(y):
    # For equally weighted seeds this minimizes pooled squared error of a two-level curve.
    left=y.cumsum(axis=-1)[...,:-1]/np.arange(1,12)
    right=(y.sum(axis=-1,keepdims=True)-y.cumsum(axis=-1)[...,:-1])/np.arange(11,0,-1)
    score=(left-right)**2*np.arange(1,12)*np.arange(11,0,-1)
    return (score>=score.max(axis=-1,keepdims=True)-1e-9).argmax(axis=-1)+1
def compare(y):
    n=len(y);x=np.arange(12,dtype=float)
    m=y.mean(0);c=int(stepfit(m))
    bootidx=bootmat(n);b=stepfit(y[bootidx].mean(1))
    freq=np.bincount(b,minlength=12)/R
    def projection(*z):
        a=np.column_stack([np.ones(12),*z]);return a@np.linalg.pinv(a)
    P=dict(linear=projection(x),quadratic=projection(x,x*x),log=projection(np.log1p(x)))
    def step(v):
        j=int(stepfit(v))
        return np.where(x<j,v[:j].mean(),v[j:].mean())
    preds={name:v@m for name,v in P.items()};preds['step']=step(m)
    cv=[];mses={}
    if n>1:
        for i in range(n):
            tr=np.delete(y,i,axis=0).mean(0)
            pred={name:v@tr for name,v in P.items()};pred['step']=step(tr)
            cv.append(dict(heldout=i,cut=int(stepfit(tr)),**{key:float(np.mean((val-y[i])**2)) for key,val in pred.items()}))
        mses={key:float(np.mean([r[key] for r in cv])) for key in preds}
    residual=y-y@P['quadratic'].T
    drop=-np.diff(y,axis=1)
    rd=-np.diff(residual,axis=1)
    signs=np.array(list(itertools.product([-1,1],repeat=n)),dtype=float)
    def pval(t):
        stat=np.abs(t.mean(0)).max()
        null=np.abs(signs@t/n).max(axis=1)
        return float(np.mean(null>=stat-1e-10))
    p=[pval((y[:,0]-y[:,-1])[:,None]),pval(rd)]
    adj=[1.,1.];running=0
    for j,i in enumerate(np.argsort(p)):
        running=max(running,min(1.,(2-j)*p[i]));adj[i]=running
    peak=int(np.argmax(np.abs(rd.mean(0))))+1
    changes=[]
    for j in range(1,12):
        z=drop[:,j-1];v,lo,hi=stats(z)
        changes.append(dict(cut=j,drop=v,lo=lo,hi=hi,positive=int((z>0).sum()),zero=int((z==0).sum()),excess=rd[:,j-1].mean(),frequency=freq[j]))
    fit=[dict(k=j,observed=m[j],**{name:v[j] for name,v in preds.items()}) for j in range(12)]
    result=dict(n=n,endpoint=stats(y[:,0]-y[:,-1]),p_endpoint=p[0],holm_endpoint=adj[0],max_residual_at=peak,p_scan=p[1],holm_scan=adj[1],cut=c,largest_drop_at=int(np.argmax(drop.mean(0)))+1,stability=float(freq[c]),mse=mses)
    if n>1:
        best=min(P,key=mses.get);ratio=mses['step']/max(mses[best],1e-12)
        gates=dict(drop=bool(changes[c-1]['drop']>=10),stable=bool(freq[c]>=.7),cv=bool(ratio<=.9),scan=bool(adj[1]<.05 and peak==c and changes[c-1]['excess']>0))
        result.update(best=best,relative_mse=float(ratio),criteria=gates,passed=all(gates.values()))
    return result,changes,fit,cv
def run(final=False):
    check()
    trials=[];units=[];fits=[];docs=[];seeds=[]
    for d in data():
        seed=d['seed'];count=0
        for k in range(12):
            path=dest/f'{seed}-{k:02}.json'
            if not path.exists():continue
            z=json.loads(path.read_text());assert z['k']==k
            a,b,c=record(d,z);trials.extend(a);units.extend(b);fits.extend(c);docs.append(z);count+=1
        if count==12:seeds.append(seed)
    if final:
        assert len(seeds)==8 and len(docs)==96 and len(fits)==192 and len(trials)==18432 and len(units)==576
    print(len(docs),'cells, complete seeds',seeds)
    if not seeds:return
    scores=aggregate([r for r in units if r['seed'] in seeds],[r for r in fits if r['seed'] in seeds])
    mat=matrices(units,seeds)
    y=mat('far')
    result,changes,fit,cv=compare(y)
    for row in cv:row['heldout']=seeds[row['heldout']]
    for g in ['far','matched','full','frozen']:
        print(g,np.round(mat(g).mean(0),1))
    print(result)
    paired=[]
    for k in range(12):
        for label,z in [('loss_from_0',y[:,0]-y[:,k]),('matched_gain',mat('matched')[:,k]-y[:,k]),('full_gain',mat('full')[:,k]-y[:,k]),('over_base',mat('matched')[:,k]-mat('frozen')[:,k]),('direction_gap',mat('far','trueA')[:,k]-mat('far','trueB')[:,k])]:
            mean,lo,hi=stats(z)
            paired.append(dict(k=k,metric=label,diff=mean,lo=lo,hi=hi))
    for name,rows in [('scores',scores),('trials',trials),('clusters',units),('fits',fits),('adjacent',changes),('models',fit),('cv',cv),('paired',paired)]:save(name,rows)
    (home/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return scores,result,changes,cv,mat,docs
if __name__=='__main__':run('--final' in sys.argv)
