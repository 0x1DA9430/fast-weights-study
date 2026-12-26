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
    for lock in ['locked.sha256','fixed.sha256','second.sha256','stock.sha256']:
        for line in (home/lock).read_text().splitlines():
            h,f=line.split()
            if f=='experiment.py' and lock=='locked.sha256':f='original_setup.txt'
            if f=='experiment.py' and lock=='fixed.sha256':f='corrected_mask.txt'
            assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    assert data()==json.loads((home/'cases.json').read_text())
    scores=[];contrasts=[];trials=[];units=[];fits=[]
    for mode,task in [('original','match'),('original','order'),('independent','match')]:
        u=collections.defaultdict(list)
        for d in data():
            s=d['seed'];p=dest/f'{mode}-{task}-{s}.json'
            if d['task']!=task or not p.exists():continue
            doc=json.loads(p.read_text())
            assert doc['unchanged'] and doc['seed']==s and doc['task']==task
            lab=doc['labels']
            for a in 'ABCD':
                f=[]
                for rev,w in enumerate(doc['worlds']):
                    z=w['details'][a]
                    assert z['lr']==w['details']['A']['lr'] and len(z['loss'])==(2 if mode=='original' else 16)
                    assert len(z['norm'])==112 and len(w['pred'][a])==48
                    assert (max(z['norm'])<=.14551 if a in 'AC' else z['clamps']==0)
                    f.append(dict(mode=mode,task=task,seed=s,arm=a,world=rev,norm=np.mean(z['norm']),maxnorm=max(z['norm']),clamps=z['clamps'],first=z['loss'][0],last=z['loss'][-1],peak=doc['peak']))
                fits.extend(f)
                for j,(split,pairs) in enumerate(d['tests'].items()):
                    flags=[];exact=[];valid=[];bias=[];ties=[];marg=[];aucs=[]
                    for rev,w in enumerate(doc['worlds']):
                        hits=[];pos=[];neg=[]
                        for i,(x,y) in enumerate(pairs):
                            l,r,top=w['pred'][a][16*j+i]
                            goal=y^rev;guess=int(r>l)
                            hits.append(guess==goal);exact.append(top==lab[goal]);valid.append(top in lab);bias.append(guess==0);ties.append(l==r)
                            marg.append((r-l)*(2*goal-1));(pos if goal else neg).append(r-l)
                            trials.append(dict(mode=mode,task=task,seed=s,arm=a,world=rev,split=split,x=x,target='AB'[goal],choice='AB'[guess],l=l,r=r,top=top))
                        flags.append(hits)
                        aucs.append(np.mean([(v>b)+.5*(v==b) for v in pos for b in neg]))
                    row=dict(mode=mode,task=task,split=split,seed=s,arm=a,acc=np.mean(flags)*100,both=np.logical_and(*flags).sum(),exact=np.mean(exact)*100,valid=np.mean(valid)*100,pctA=np.mean(bias)*100,ties=sum(ties),margin=np.mean(marg),auc=np.mean(aucs)*100,norm=np.mean([k['norm'] for k in f]),clamps=np.mean([k['clamps'] for k in f]))
                    units.append(row);u[split,a].append(row)
        if not u:continue
        for (split,a),rs in u.items():
            avg,lo,hi=boot([x['acc'] for x in rs])
            z=dict(mode=mode,task=task,split=split,arm=a,n=len(rs),acc=avg,lo=lo,hi=hi,both=sum(x['both'] for x in rs))
            for k in ['exact','valid','pctA','ties','margin','auc','norm','clamps']:z[k]=np.mean([x[k] for x in rs])
            scores.append(z)
            if split=='far':print(mode,task,len(rs),a,*[round(float(z[k]),3) for k in ['acc','norm','exact','auc','pctA']])
        A,B,C,D=[np.array([r['acc'] for r in u['far',a]]) for a in 'ABCD']
        for i,(k,x) in enumerate([('objective',(C+D-A-B)/2),('release',(B+D-A-C)/2),('interaction',D-C-B+A),('B-A',B-A),('C-A',C-A),('D-B',D-B),('D-C',D-C)]):
            avg,lo,hi=boot(x)
            contrasts.append(dict(mode=mode,task=task,factor=k,estimate=avg,lo=lo,hi=hi,wins=sum(x>0),ties=sum(x==0),p=test(x) if mode=='original' and i<3 else '',holm=''))
    main=sorted([r for r in contrasts if r['p']!=''],key=lambda r:r['p'])
    last=0
    for j,r in enumerate(main):
        last=max(last,min(1,(6-j)*r['p']));r['holm']=last
    if final:
        assert len(trials)==9216 and len(fits)==192 and len(units)==288 and len(main)==6
    for name,rows in [('scores',scores),('effects',contrasts),('trials',trials),('clusters',units),('fits',fits)]:save(name,rows)
    return scores,contrasts
if __name__=='__main__':run('--final' in sys.argv)
