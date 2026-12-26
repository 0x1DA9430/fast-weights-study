"""Recompute the complete tables using only saved data, Python and NumPy."""
from design import *
import itertools, csv, math, functools
import numpy as np
conditions=[str(j) for j in K]+['blank','text']
testnames=['recover','one','match_vs_one','diagonal','isolation']
def names(j):return [j] if j in ('0','text') else [f'{j}_0',f'{j}_1']
def save(stem,rows):
    assert rows
    with (home/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
@functools.cache
def boot(n):return np.random.default_rng(12017).integers(n,size=(20000,n))
def stats(v):
    v=np.asarray(v,dtype=float)
    assert v.ndim==1 and np.isfinite(v).all()
    lo,hi=np.percentile(v[boot(len(v))].mean(1),[2.5,97.5])
    return [float(v.mean()),float(lo),float(hi)]
def sanity(d,z):
    assert z['seed']==d['seed'] and z['k'] in K and z['unchanged']
    assert set(d['novel']).isdisjoint(d['alphabet'])
    assert all(set(map(int,q.split())).issubset(d['novel']) and (q[0]==q[-1])==bool(y) for q,y in d['tests']['far'])
    assert len(set(sum(d['banks'],[])))==22
    for ep in range(4):
        batches=d['batches'][4*ep:4*ep+4]
        assert len(batches)==4 and all(len(set(b))==23 for b in batches)
        assert sorted(sum([b[11:] for b in batches],[]))==list(range(48))
    prefix=z['prefixes']; head=prefix['0']; qm,us=z['marks']
    assert len(head)==12 and len(prefix['text'])==len(head)+120
    assert set(prefix)==set(z['baseline'])==set(sum([names(j) for j in conditions],[]))
    for b in range(2):
        src=prefix[f'11_{b}']
        for j in P:
            u=prefix[f'{j}_{b}']
            assert u==src[-20*j-len(head):] and u[-len(head):]==head
            assert u[18:20*j:20]==[qm]*j and u.count(qm)==j
        blank=prefix[f'6_{b}'].copy();blank[18:120:20]=[us]*6
        assert blank==prefix[f'blank_{b}']
    assert len(z['worlds'])==2
    for w in z['worlds']:
        assert set(w['pred'])==set(prefix)
        assert len(w['norm'])==112 and max(w['norm'])<=.14551
        assert len(w['loss'])==len(w['correct'])==len(w['grads'])==16
        assert (w['probe']>0)==bool(z['k'])
def fits(z):
    for rev,w in enumerate(z['worlds']):
        yield dict(seed=z['seed'],train=z['k'],rev=rev,steps=len(w['loss']),tokens=16*23*20,
          first_loss=np.mean(w['loss'][:4]),last_loss=np.mean(w['loss'][-4:]),
          first_online=100*sum(w['correct'][:4])/48,last_online=100*sum(w['correct'][-4:])/48,
          norm=np.mean(w['norm']),grad=np.mean(w['grads']),clamps=w['clamps'],probe=w['probe'],peak=z['peak'])
def score(d,z,train,queries,trials):
    rows=[]
    ab=z['labels']
    for j in conditions:
        for bank,key in enumerate(names(j)):
            paired=[];exact=[];valid=[];qu=[];bl=[];ties=[];margin=[];auc=[];bias=[];loss=[]
            for rev,results in enumerate(queries):
                raw=results[key];assert len(raw)==16
                hits=[];pos=[];neg=[];delta=[]
                for i,((x,y),(a,b,top)) in enumerate(zip(d['tests']['far'],raw)):
                    assert math.isfinite(a+b)
                    truth=y^rev; choice=int(b>a); token=z['tokens'][str(top)]
                    hits.append(truth==choice);ties.append(a==b);valid.append(top in ab)
                    exact.append(top==ab[truth]); qu.append(token.strip()=='?'); bl.append(token.strip()=='_')
                    v=(b-a)*(2*truth-1)
                    margin.append(v);loss.append(np.logaddexp(0,-v))
                    (pos if truth else neg).append(b-a);delta.append(b-a)
                    trials.append(dict(seed=d['seed'],train=train,test=j,bank=bank,rev=rev,question=i,
                       triple=x,truth='AB'[truth],choice='AB'[choice],logit_A=a,logit_B=b,top_id=top,
                       token_repr=repr(token),ab_ok=int(hits[-1]),exact_ok=int(exact[-1])))
                assert len(pos)==len(neg)==8
                paired.append(hits);bias.append(abs(np.mean(delta)))
                auc.append(np.mean([(p>n)+.5*(p==n) for p in pos for n in neg]))
            rates=dict(ab=paired,exact=exact,valid=valid,question=qu,blank=bl,
                 both=np.logical_and(*paired),auc=auc,tie=ties,equal_B=paired[0],equal_A=paired[1])
            rows.append(dict(seed=d['seed'],train=train,test=j,bank=bank,
                **{f:100*np.mean(v) for f,v in rates.items()},
                margin=np.mean(margin),abs_bias=np.mean(bias),logloss=np.mean(loss)))
    return rows
def aggregate(bankrows,seeds):
    metrics=list(bankrows[0])[4:];byseed=[];scores=[]
    for k in K+['base']:
        for j in conditions:
            unit=[]
            for s in seeds:
                g=[r for r in bankrows if r['seed']==s and r['train']==k and r['test']==j]
                assert len(g)==len(names(j))
                rec=dict(seed=s,train=k,test=j,**{m:np.mean([r[m] for r in g]) for m in metrics})
                if k=='base':assert rec['ab']==50 and rec['both']==0
                byseed.append(rec);unit.append(rec)
            out=dict(train=k,test=j,n_seeds=len(seeds),predictions=32*len(seeds)*len(names(j)))
            for m in metrics:
                out[m],out[m+'_lo'],out[m+'_hi']=stats([r[m] for r in unit])
            for b in range(len(names(j))):
                out[f'ab_bank{b}']=np.mean([r['ab'] for r in bankrows if r['train']==k and r['test']==j and r['bank']==b])
            out.setdefault('ab_bank1','')
            scores.append(out)
    return byseed,scores
def comparisons(units,metric,seeds):
    v={(k,j):np.array([r[metric] for r in units if r['train']==k and r['test']==j]) for k in K for j in conditions}
    def vec(k,j):return v[k,str(j)]
    def col(j,ks=P):return np.mean([vec(k,j) for k in ks],axis=0)
    def diag(ks=P):return np.mean([vec(k,k) for k in ks],axis=0)
    def off():return np.mean([vec(k,j) for k in P for j in P if j!=k],axis=0)
    tests={'recover':(diag(),col(0)), 'one':(col(1,P[1:]),col(0,P[1:])),
           'match_vs_one':(diag(P[1:]),col(1,P[1:])), 'diagonal':(diag(),off()),
           'isolation':(vec(0,0),col(0))}
    assert list(tests)==testnames
    tests.update({'one_all':(col(1),col(0)),'eleven_vs_one':(col(11),col(1)),
       'six_vs_none':(col(6),col(0)),'six_vs_blank':(col(6),col('blank')),
       'six_vs_text':(col(6),col('text')),'blank_vs_text':(col('blank'),col('text')),
       'text_vs_none':(col('text'),col(0)), 'blank_vs_none':(col('blank'),col(0)),
       'zero_one_vs_none':(vec(0,1),vec(0,0)), 'zero_eleven_vs_none':(vec(0,11),vec(0,0))})
    for k in P:
        tests[f'match_{k}_vs_none']=(vec(k,k),vec(k,0))
        tests[f'match_{k}_vs_one']=(vec(k,k),vec(k,1))
    for a,b in zip(P[1:],P):
        tests[f'step_{a}_vs_{b}']=(col(a),col(b))
    signs=np.array(list(itertools.product([-1,1],repeat=len(seeds))))
    rows=[]; detail=[]
    for name,(a,b) in tests.items():
        d=a-b
        value,lo,hi=stats(d)
        p=float(np.mean(np.abs(signs@d)>=abs(d.sum())-1e-9)) if name in testnames and metric=='ab' else ''
        rec=dict(metric=metric,contrast=name,left=a.mean(),right=b.mean(),difference=value,low=lo,high=hi,
            win=int((d>1e-9).sum()),tie=int((abs(d)<=1e-9).sum()),lose=int((d< -1e-9).sum()),raw_p=p,holm_p='')
        rows.append(rec)
        for s,l,r,x in zip(seeds,a,b,d):detail.append(dict(seed=s,metric=metric,contrast=name,left=l,right=r,difference=x))
    if metric=='ab':
        last=0
        for num,row in enumerate(sorted(rows[:5],key=lambda r:r['raw_p'])):
            last=max(last,min(1,(5-num)*row['raw_p']));row['holm_p']=last
    return rows,detail
def main(final):
    check();bankrows=[];trials=[];seeds=[];training=[]
    for d in data():
        s=d['seed'];paths=[home/'data'/f'{s}-{k:02}.json' for k in K]
        if not all(p.is_file() for p in paths):
            assert not final,s
            continue
        seeds.append(s)
        for k,path in zip(K,paths):
            z=json.loads(path.read_text());sanity(d,z);assert z['k']==k
            if not k:
                base=z['baseline'];prefixes=z['prefixes']
                bankrows.extend(score(d,z,'base',[base,base],trials))
            else:
                assert base==z['baseline'] and prefixes==z['prefixes']
            bankrows.extend(score(d,z,k,[w['pred'] for w in z['worlds']],trials))
            training.extend(fits(z))
    assert seeds
    if final:assert len(seeds)==10 and len(training)==120
    units,scores=aggregate(bankrows,seeds)
    table=[];detail=[]
    for m in ['ab','exact','valid','question','both','auc','abs_bias']:
        r,t=comparisons(units,m,seeds);table+=r;detail+=t
    for name,rows in [('scores',scores),('clusters',units),('banks',bankrows),('trials',trials),('fits',training),('contrasts',table),('paired',detail)]:save(name,rows)
    print(len(seeds),'seeds',len(training),'fits',len(trials),'scored predictions including paired baseline')
    for m in ['ab','exact']:
        print(m,'  ',*conditions)
        for k in K:
            print('%2s'%k,' '.join('%5.1f'%r[m] for r in scores if r['train']==k))
    if final:
        for r in table[:5]:print(r['contrast'],r['difference'],r['low'],r['high'],r['holm_p'])
if __name__=='__main__':main('--final' in sys.argv)
