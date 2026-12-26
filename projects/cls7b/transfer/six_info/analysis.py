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
    s,k=d['seed'],z['arm']; ab=z['labels'][:2]
    assert s==z['seed'] and z['unchanged'] and len(z['worlds'])==2
    assert set(d['novel']).isdisjoint(d['alphabet'])
    assert all(set(map(int,x.split())).issubset(d['novel']) for x,y in d['tests']['far'])
    assert len(z['baseline'])==48 and len(d['batches'])==16
    assert set(k for k in d['order'])==set(arms)
    assert all(len(set(ix))==18 for ix in d['batches'])
    for i in range(4):
        assert sorted(sum([ix[6:] for ix in d['batches'][4*i:4*i+4]],[]))==list(range(48))
    trials=[];units=[];fits=[]
    for rev,w in enumerate(z['worlds']):
        assert len(w['norm'])==112 and max(w['norm'])<=.14551
        assert len(w['pred'])==48 and (w['probe']>0)==(k!='F')
        assert len(w['loss'])==len(w['correct'])==len(w['grads'])==16
        if k=='F':assert w['matched']==w['pred'][32:] and w['frozen']==z['baseline'][32:]
        if k=='A':assert w['matched']==w['good']
        assert w['shown']==[support_labels(d,j,k,rev) for j in range(16)]
        fits.append(dict(seed=s,arm=k,world=rev,steps=len(w['grads']),tokens=16*18*20,probe=w['probe'],clamps=w['clamps'],norm=np.mean(w['norm']),first_loss=np.mean(w['loss'][:4]),last_loss=np.mean(w['loss'][-4:]),first_acc=sum(w['correct'][:4])/48*100,last_acc=sum(w['correct'][-4:])/48*100,gradient=np.mean(w['grads']),peak=z['peak']))
    for j,g in enumerate(['seen','near','far','matched','good','bad','frozen']):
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
                trials.append(dict(seed=s,arm=k,world=rev,split=g,question=i,triple=x,target='AB'[truth],choice='AB'[guess],logit_A=l,logit_B=r,top=top))
                flags.append(guess==truth);exact.append(top==ab[truth]);valid.append(top in ab);bias.append(guess==0);ties.append(r==l)
                v=(r-l)*(2*truth-1)
                margin.append(v);loss.append(np.logaddexp(0,-v))
                u=(r-l-cut)*(2*truth-1);ctr.append(float(u>0)+.5*float(u==0))
                (pos if truth else neg).append(r-l)
            hits.append(flags);aucs.append(np.mean([(v>b)+.5*(v==b) for v in pos for b in neg]))
        units.append(dict(seed=s,arm=k,split=g,accuracy=100*np.mean(hits),both=int(np.logical_and(*hits).sum()),exact=100*np.mean(exact),valid=100*np.mean(valid),auc=100*np.mean(aucs),pctA=100*np.mean(bias),ties=sum(ties),margin=np.mean(margin),logloss=np.mean(loss),trueB=np.mean(hits[0])*100,trueA=np.mean(hits[1])*100,centered=100*np.mean(ctr) if j<3 else ''))
    return trials,units,fits

def aggregate(units,fits):
    scores=[]
    for k in arms:
        for g in ['seen','near','far','matched','good','bad','frozen']:
            rows=[r for r in units if r['split']==g and r['arm']==k]
            if not rows:continue
            rec=dict(arm=k,split=g,n=len(rows),both=sum(r['both'] for r in rows),ties=sum(r['ties'] for r in rows))
            for col in ['accuracy','exact','valid','auc','pctA','margin','logloss','trueB','trueA','centered']:
                if rows[0][col]=='':rec[col]=rec[col+'_lo']=rec[col+'_hi']='';continue
                rec[col],rec[col+'_lo'],rec[col+'_hi']=stats([r[col] for r in rows])
            for field in ['first_acc','last_acc','first_loss','last_loss','norm','gradient','clamps']:
                rec[field]=np.mean([r[field] for r in fits if r['arm']==k])
            scores.append(rec)
    return scores
def matrices(units,seeds):
    lookup={(r['seed'],r['arm'],r['split']):r for r in units}
    def mat(split,key='accuracy'):return np.array([[lookup[s,k,split][key] for k in arms] for s in seeds],dtype=float)
    return mat

def test(v):
    return float(np.mean([abs(np.dot(v,z))>=abs(sum(v))-1e-8 for z in itertools.product([-1,1],repeat=len(v))]))
def effects(mat):
    out=[]
    def add(name,v,main=False):
        avg,lo,hi=stats(v)
        out.append(dict(contrast=name,estimate=avg,lo=lo,hi=hi,wins=int((v>0).sum()),ties=int((v==0).sum()),losses=int((v<0).sum()),p=test(v) if main else '',holm=''))
    y=mat('far')
    groups={a:y[:,j] for j,a in enumerate(arms)}
    for i,(a,b) in enumerate(['CA','CB','FC','DA','EA','FA','BA','FB','FD','FE','CD','CE','DE']):
        add(a+'-'+b,groups[a]-groups[b],i<5)
    last=0
    for i,r in enumerate(sorted(out[:5],key=lambda v:v['p'])):
        last=max(last,min(1.,(5-i)*r['p']));r['holm']=last
    for i,a in enumerate(arms):
        add(a+' good-far',mat('good')[:,i]-y[:,i])
        add(a+' far-bad',y[:,i]-mat('bad')[:,i])
        add(a+' good-bad',mat('good')[:,i]-mat('bad')[:,i])
        add(a+' matched-frozen',mat('matched')[:,i]-mat('frozen')[:,i])
    return out
def run(final=False):
    check()
    docs=[];units=[];fits=[];trials=[];seeds=[];switches=[]
    for d in data():
        s=d['seed']
        if not all((dest/f'{s}-{arm}.json').exists() for arm in arms):continue
        seeds.append(s);ref=None
        for arm in arms:
            z=json.loads((dest/f'{s}-{arm}.json').read_text())
            assert z['arm']==arm
            if ref is None:ref=z['baseline']
            assert ref==z['baseline']
            a,b,c=record(d,z);trials+=a;units+=b;fits+=c;docs.append(z)
            for rev,w in enumerate(z['worlds']):
                h=lambda g:np.array([int(r>l) for l,r,_ in w[g]])
                goal=np.array([v^rev for x,v in d['tests']['far']])
                g=h('good');bad=h('bad')
                switches.append(dict(seed=s,arm=arm,world=rev,follow=int(((g==goal)&(bad!=goal)).sum()),oppose=int(((g!=goal)&(bad==goal)).sum()),stay_right=int(((g==goal)&(bad==goal)).sum()),stay_wrong=int(((g!=goal)&(bad!=goal)).sum())))
    print(len(list(dest.glob('*.json'))),'cells, complete seeds',seeds)
    if final:assert len(seeds)==10 and len(trials)==13440 and len(units)==420 and len(fits)==len(switches)==120 and len(docs)==60
    if not seeds:return
    scores=aggregate(units,fits)
    mat=matrices(units,seeds);contrasts=effects(mat)
    for g in ['far','matched','good','bad','frozen']:
        print(g,np.round(mat(g).mean(0),1))
    print('primary',[(r['contrast'],round(r['estimate'],2),r['holm']) for r in contrasts[:5]])
    for name,rows in [('scores',scores),('trials',trials),('clusters',units),('fits',fits),('switches',switches),('contrasts',contrasts)]:save(name,rows)
    return scores,contrasts,switches,mat,docs
if __name__=='__main__':run('--final' in sys.argv)
