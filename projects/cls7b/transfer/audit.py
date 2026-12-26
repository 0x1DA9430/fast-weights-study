import stats as stx
from stats import *
from crossdata import challenge,variants
def get(file):
    return list(csv.DictReader((summary/(file+'.csv')).open(encoding='utf-8-sig')))
def compare(set_,task,group,units,x,y):
    def scores(m):
        return {int(r['seed']):float(r['accuracy']) for r in units if r['task']==task and r['split']==group and r['method']==m}
    a,b=scores(x),scores(y)
    assert a.keys()==b.keys()
    diffs=[a[s]-b[s] for s in a]
    p,l,h=boot(diffs)
    return dict(dataset=set_,task=task,split=group,x=x,y=y,n=len(a),diff=p,lo=l,hi=h,wins=sum(d>0 for d in diffs),ties=diffs.count(0),losses=sum(d<0 for d in diffs),one_sided=signflip(diffs))
def check():
    units=get('clusters');extra=get('extra_clusters')
    contrasts=[]
    for t in tasks:
        contrasts.append(compare('main',t,'far',units,'cls','full'))
        for a,b in [('supervised','shuffled'),('supervised','long'),('long','fw')]:
            contrasts.append(compare('extra',t,'far',extra,a,b))
    for line in (data_root/'cross.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((data_root/f).read_bytes()).hexdigest()==h
    test_arms=['base','fw','supervised','shuffled','full']
    us=[];rs=[]
    stx.groups=variants
    for d in json.loads((data_root/'cross-cases.json').read_text()):
        assert d==challenge(d['seed'])
        p=raw/f"cross-match-{d['seed']}.json"
        if not p.exists():continue
        doc=json.loads(p.read_text())
        assert doc['unchanged'] and doc['seed']==d['seed'] and doc['task']=='match'
        assert all(len(w['pred'][a])==64 for w in doc['worlds'] for a in test_arms)
        r,u=collect(d,doc,test_arms);us+=u;rs+=r
    table=aggregate(us,test_arms)
    save('cross_trials',rs);save('cross_clusters',us);save('cross_scores',table)
    if len(us):
        for g in variants:contrasts.append(compare('cross','match',g,us,'supervised','shuffled'))
        for r in table:
            if r['method'] in ('supervised','fw','full','shuffled'):print(r['split'],r['method'],r['accuracy'],r['both'])
    save('exploration',contrasts)
    if '--final' in sys.argv:assert len(us)==120 and len(rs)==3840
    diag=[];changes=[]
    for prefix,cases_,arms_ in [('',cases,arms),('extra_',json.loads((data_root/'extra-cases.json').read_text()),['long','supervised','shuffled','fw','full'])]:
        idx=collections.defaultdict(dict)
        for r in get(prefix+'trials'):
            if r['task']=='order' and r['split']=='far':
                idx[int(r['seed']),r['method']][r['triple'],int(r['world'])]=int(r['hit'])
        for d in cases_:
            s=d['seed']
            if d['task']!='order' or (s,'fw') not in idx:continue
            arr=d['tests']['far']
            # Fit the same family of one-position rules in each world. Tie break by lower cut, then orientation.
            simple={}
            for w in [0,1]:
                opts=[(sum(((int(x[0])>k)^inv)==(y^w) for x,y in d['examples']),k,inv) for k in range(9) for inv in [0,1]]
                _,cut,inv=max(opts,key=lambda t:t[0])
                for x,y in arr:simple[x,w]=int(((int(x[0])>cut)^inv)==(y^w))
            for a in arms_+['first_digit_threshold']:
                values=simple if a=='first_digit_threshold' else idx[s,a]
                assert len(values)==32
                four=[all(values[u,w] for u in (x,x[::-1]) for w in [0,1]) for x,y in arr if y]
                assert len(four)==8
                for j in (0,4):
                    for (x,y),(z,b) in itertools.combinations(arr,2):
                        if y!=b and x[j]+x[2]==z[j]+z[2]:
                            hits=[values[r,w] for r in [x,z] for w in [0,1]]
                            changes.append(dict(dataset=prefix.rstrip('_') or 'main',seed=s,method=a,changed='last' if j==0 else 'first',question1=x,question2=z,both_worlds_both_correct=int(all(hits)),correct=sum(hits)))
                diag.append(dict(dataset=prefix.rstrip('_') or 'main',seed=s,method=a,accuracy=100*avg(values.values()),quartets=100*avg(four)))
    save('order_shortcut',diag);save('order_one_digit',changes)
    for split in ['main','extra']:
        for a in ['fw','full','supervised','first_digit_threshold']:
            sub=[r for r in diag if r['dataset']==split and r['method']==a]
            if sub:print(split,a,len(sub),round(avg(r['accuracy'] for r in sub),2),round(avg(r['quartets'] for r in sub),2))
    if '--final' in sys.argv:assert len(diag)==132
if __name__=='__main__':check()
