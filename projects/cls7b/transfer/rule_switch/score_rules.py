"""Score each rule and its paired adaptation on exactly the same questions."""
from design import *
import numpy as np
import csv, functools
from statistics import mean
shapes=['xxx','xxy','xyx','xyy','xyz']
weights=dict(zip(shapes,[.25,.25,.25,.125,.125]))
def dump(stem,rows):
    with (home/(stem+'.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,list(rows[0]))
        w.writeheader();w.writerows(rows)
def csvrows(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
@functools.cache
def indices(n):return np.random.default_rng(190117).integers(0,n,size=(20000,n))
def stats(vals):
    a=np.array(vals,dtype=float)
    assert a.ndim==1 and np.isfinite(a).all()
    lo,hi=np.percentile(a[indices(len(a))].mean(axis=1),[2.5,97.5])
    return float(a.mean()),float(lo),float(hi)
def check_case(d,z):
    assert d['seed']==z['seed'] and z['unchanged'] and z['targets']==[362,425]
    assert len(z['baseline'])==280 and list(z['fits'])==d['order']
    assert set(d['train_digits']).isdisjoint(d['test_digits'])
    for inputs,seq in [(z['train_ids'],d['examples']),(z['query_ids'],sum(d['tests'].values(),[]))]:
        assert len(inputs)==len(seq)
        for ids,q in zip(inputs,seq):
            assert ids==[2227,1817,23725,311,362,476,425,1667,825,12966,5912,624,int(q[0])+15,220,int(q[2])+15,220,int(q[4])+15,589]
    for ix in range(4):
        assert sorted(sum(d['batches'][ix*4:(ix+1)*4],[]))==list(range(48))
    for key,w in z['fits'].items():
        assert len(w['pred'])==280
        assert len(w['norm'])==112 and max(w['norm'])<.14551
        assert len(w['loss'])==len(w['grads'])==len(w['correct'])==16
def score(d,z):
    check_case(d,z)
    fits=[];trials=[];summary=[];groups=[]
    s=d['seed']
    for arm,w in z['fits'].items():
        fits.append(dict(seed=s,arm=arm,first_online=100*sum(w['correct'][:4])/48,
          last_online=100*sum(w['correct'][-4:])/48,first_loss=mean(w['loss'][:4]),
          last_loss=mean(w['loss'][-4:]),clamps=w['clamps'],mean_norm=mean(w['norm']),
          mean_grad=mean(w['grads']),time=w['seconds'],peak=z['peak']))
    first=0
    for split,questions in d['tests'].items():
        for source in ['R','S','base','fixed12','flip12']:
            def raw(k,i):
                if source=='base':return z['baseline'][i]
                if source in ('fixed12','flip12'):return z['fits']['R12']['pred'][i]
                return z['fits'][source+'1'+str(k)]['pred'][i]
            items={}
            for j,q in enumerate(questions):
                truth=pair(q);pr=[];ok=[];topok=[];valid=[];ties=[]
                for k in (2,3):
                    a,b,top=raw(k,j+first)
                    assert np.isfinite([a,b]).all()
                    label=int(b>a) ^ int(source=='flip12' and k==3)
                    pr.append(label);ties.append(a==b);ok.append(label==truth[k-2])
                    topok.append(top==z['targets'][truth[k-2]]);valid.append(top in z['targets'])
                    if source in ('R','S','base'):
                        trials.append(dict(seed=s,split=split,source=source,rule='1'+str(k),q=q,pattern=pattern(q),
                            gold='AB'[truth[k-2]],choice='AB'[label],logit_A=a,logit_B=b,top=top,
                            correct=int(ok[-1]),top_correct=int(topok[-1])))
                rec=dict(acc12=ok[0],acc13=ok[1],both=all(ok),change=pr[0]!=pr[1],
                      tie=mean(ties),wrong_both=not any(ok))
                if source not in ('fixed12','flip12'):
                    rec.update(top12=topok[0],top13=topok[1],top_both=all(topok),valid=mean(valid))
                items[q]=rec
            def emit(key,values):
                summary.extend([dict(seed=s,split=split,source=source,group=key,metric=m,value=100*v) for m,v in values.items()])
            tags={pat:[v for x,v in items.items() if pattern(x)==pat] for pat in shapes}
            cells={pat:{m:mean(x[m] for x in values) for m in values[0]} for pat,values in tags.items() if values}
            for key,v in cells.items():emit(key,v)
            def agg(group,ws):
                if all(tag in cells for tag in ws):
                    emit(group,{m:sum(w*cells[tag][m] for tag,w in ws.items()) for m in next(iter(cells.values()))})
            agg('macro',weights)
            agg('conflict',dict(xxy=.5,xyx=.5))
            agg('agree',dict(xxx=.5,xyy=.25,xyz=.25))
            agg('AA',dict(xyy=.5,xyz=.5))
            emit('natural',{m:mean(x[m] for x in items.values()) for m in next(iter(items.values()))})
            if split=='far':
                strict=[];strict_top=[]
                for x,y,v in itertools.permutations(d['test_digits'],3):
                    batch=[f'{x} {x} {x}',f'{x} {x} {y}',f'{x} {y} {x}',f'{x} {y} {y}',f'{x} {y} {v}']
                    flags=[items[q]['both'] for q in batch]
                    strict.append(all(flags))
                    if 'top_both' in items[batch[0]]:strict_top.append(all(items[q]['top_both'] for q in batch))
                    groups.append(dict(seed=s,source=source,x=x,y=y,z=v,all_10=int(strict[-1]),
                        top_all_10=int(strict_top[-1]) if strict_top else ''))
                emit('blocks',dict(both=mean(strict),**(dict(top_both=mean(strict_top)) if strict_top else {})))
        first+=len(questions)
    return fits,trials,summary,groups
tests=[('R12-base','macro','acc12','base'),('R12-S12','macro','acc12','S'),
       ('R13-base','macro','acc13','base'),('R13-S13','macro','acc13','S'),
       ('conflict','conflict','both','S'),('agree','agree','both','S')]
def run(final=True):
    check()
    fit=[];trials=[];units=[];blocks=[];done=[]
    for d in data():
        path=home/'data'/f"{d['seed']}.json"
        if not path.is_file():
            assert not final,path
            continue
        done.append(d['seed'])
        rows=score(d,json.loads(path.read_text()))
        for out,vals in zip([fit,trials,units,blocks],rows):out.extend(vals)
    assert done
    if final:assert len(done)==len(seeds)==16
    measures={}
    for r in units:
        k=(r['split'],r['source'],r['group'],r['metric'])
        measures.setdefault(k,[]).append(r['value'])
    scores=[]
    for k,v in measures.items():
        assert len(v)==len(done)
        value,lo,hi=stats(v)
        scores.append(dict(split=k[0],source=k[1],group=k[2],metric=k[3],n=len(v),mean=value,lo=lo,hi=hi))
    def get(source,group,metric):return np.asarray(measures['far',source,group,metric])
    sgn=np.array(list(itertools.product([-1,1],repeat=len(done))),dtype=float)
    paired=[];contrasts=[]
    for name,group,m,ref in tests:
        a,b=get('R',group,m),get(ref,group,m)
        diff=a-b
        value,lo,hi=stats(diff)
        p=float(np.mean(np.abs(sgn@diff)>=abs(diff.sum())-1e-8))
        contrasts.append(dict(name=name,left=a.mean(),right=b.mean(),difference=value,lo=lo,hi=hi,
          wins=int((diff>1e-8).sum()),ties=int((np.abs(diff)<1e-8).sum()),losses=int((diff< -1e-8).sum()),raw_p=p,holm_p=None))
        for s,a0,b0,z in zip(done,a,b,diff):
            paired.append(dict(seed=s,name=name,left=a0,right=b0,difference=z))
    last=0
    for pos,rec in enumerate(sorted(contrasts,key=lambda q:q['raw_p'])):
        last=max(last,min(1,(len(contrasts)-pos)*rec['raw_p']))
        rec['holm_p']=last
    for name,rows in [('fits',fit),('trials',trials),('clusters',units),('blocks',blocks),
                      ('scores',scores),('contrasts',contrasts),('paired',paired)]:dump(name,rows)
    print(len(done),'seeds',len(fit),'fits',len(trials),'scoring rows',max(x['peak'] for x in fit),'GiB')
    if final:
        for c in contrasts:print(c)
    return scores,contrasts
if __name__=='__main__':run('--final' in sys.argv)
