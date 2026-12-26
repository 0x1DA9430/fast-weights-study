from design import *
import numpy as np, csv,itertools,collections
dest=home/'data'
def save(name,rows):
    if not rows:return
    with (home/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def boot(v):
    a=np.array(v,float)
    ci=np.percentile(np.random.default_rng(140).choice(a,(20000,len(a))).mean(1),[2.5,97.5])
    return [round(float(x),6) for x in [a.mean(),*ci]]
def test(v):
    return sum(abs(np.dot(v,z))>=abs(sum(v))-1e-8 for z in itertools.product([-1,1],repeat=len(v)))/2**len(v)
def run(final):
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    assert data()==json.loads((home/'cases.json').read_text())
    trials=[];units=[];fits=[];scores=[];effects=[];docs=[]
    u=collections.defaultdict(list)
    for d in data():
        s=d['seed'];p=dest/f'{s}.json'
        if not p.exists():continue
        doc=json.loads(p.read_text());docs.append(doc)
        assert doc['seed']==s and doc['unchanged'] and len(doc['worlds'])==2
        for i in range(0,16,4):assert sorted(sum(doc['batches'][i:i+4],[]))==list(range(48))
        for rev,w in enumerate(doc['worlds']):
            assert w['mask_probe']>0
            for a in 'ABCD':
                z=w['details'][a]
                assert len(z['norm'])==112 and max(z['norm'])<=.14551
                assert len(z['loss'])==len(z['correct'])==16 and len(z['grads'])==(2 if a in 'AB' else 16)
                fits.append(dict(seed=s,world=rev,arm=a,steps=len(z['grads']),tokens=doc['length']*192,probe=w['mask_probe'],clamps=z['clamps'],norm=np.mean(z['norm']),first_loss=np.mean(z['loss'][:4]),last_loss=np.mean(z['loss'][-4:]),first_acc=sum(z['correct'][:4])/48*100,last_acc=sum(z['correct'][-4:])/48*100,peak=doc['peak']))
        for a in ['A','B','C','D','base']:
            for j,g in enumerate(['seen','near','far','restored']):
                q=d['tests']['far' if j==3 else g]
                flags=[];exact=[];pctA=[];auc=[];margin=[]
                for rev,w in enumerate(doc['worlds']):
                    if j==3:values=w['ctx'][a]
                    else:values=(w['pred'][a] if a!='base' else doc['baseline'])[16*j:16*j+16]
                    assert len(values)==16
                    hits=[];pos=[];neg=[]
                    for (x,y),(l,r,top) in zip(q,values):
                        truth=y^rev;guess=int(r>l)
                        trials.append(dict(seed=s,arm=a,world=rev,split=g,x=x,target='AB'[truth],choice='AB'[guess],logit_A=l,logit_B=r,top=top))
                        exact.append(top==doc['labels'][truth]);pctA.append(guess==0);hits.append(guess==truth)
                        margin.append((2*truth-1)*(r-l));(pos if truth else neg).append(r-l)
                    flags.append(hits)
                    auc.append(np.mean([(v>b)+.5*(v==b) for v in pos for b in neg]))
                row=dict(seed=s,arm=a,split=g,accuracy=100*np.mean(flags),both=np.logical_and(*flags).sum(),exact=100*np.mean(exact),auc=100*np.mean(auc),pctA=100*np.mean(pctA),margin=np.mean(margin))
                units.append(row);u[a,g].append(row)
    if not docs:
        assert not final
        return
    for (a,g),rs in u.items():
        avg,lo,hi=boot([r['accuracy'] for r in rs])
        x=dict(arm=a,split=g,n=len(rs),accuracy=avg,lo=lo,hi=hi,both=sum(r['both'] for r in rs))
        for k in ['exact','auc','pctA','margin']:x[k]=np.mean([r[k] for r in rs])
        scores.append(x)
        if g in ['far','restored']:print(len(rs),a,g,avg,'both',x['both'],'exact',round(x['exact'],1))
    def vec(a,g):return np.array([r['accuracy'] for r in u[a,g]])
    A,B,C,D=[vec(a,'far') for a in 'ABCD']
    lift={a:vec(a,'restored')-vec(a,'far') for a in 'ABCD'}
    for i,(key,v) in enumerate([('steps',(C+D-A-B)/2),('isolation',(B+D-A-C)/2),('interaction',D-C-B+A),('B-A',B-A),('D-C',D-C),('C-A',C-A),('D-B',D-B),*[(a+' gain',diff) for a,diff in lift.items()],('gain A-B',lift['A']-lift['B']),('gain C-D',lift['C']-lift['D'])]):
        avg,lo,hi=boot(v)
        effects.append(dict(factor=key,diff=avg,lo=lo,hi=hi,wins=sum(v>0),ties=sum(v==0),losses=sum(v<0),p=test(v) if i<3 else '',holm=''))
    last=0
    for j,x in enumerate(sorted(effects[:3],key=lambda r:r['p'])):
        last=max(last,min(1,(3-j)*x['p']));x['holm']=last
    if final:assert len(trials)==5120 and len(units)==160 and len(fits)==64 and len(docs)==8
    for k,rs in [('scores',scores),('trials',trials),('effects',effects),('fits',fits),('clusters',units)]:save(k,rs)
    directions=[]
    for a in ['A','B','C','D','base']:
        for rev in (0,1):
            for g in ['far','restored']:
                rs=[v for v in trials if v['arm']==a and v['world']==rev and v['split']==g]
                directions.append(dict(arm=a,match_label='BA'[rev],split=g,accuracy=100*np.mean([v['choice']==v['target'] for v in rs]),pctA=100*np.mean([v['choice']=='A' for v in rs])))
    save('directions',directions)
    return scores,effects,fits,docs
if __name__=='__main__':run('--final' in sys.argv)
