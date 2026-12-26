"""Offline paired assessment. No model dependencies."""
import csv,sys,itertools,json
from collections import defaultdict
import numpy as np
import design as ds
from design import home
def dump(name,records):
    with (home/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.DictWriter(fp,list(records[0]));w.writeheader();w.writerows(records)
def rates(seed,arm,split,rows):
    return dict(seed=seed,arm=arm,split=split,n=len(rows),
                **{key:sum(r[key] for r in rows) for key in cols})
cols='R12 R13 both top12 top13 top_both AA AB BA BB swap tie12 tie13'.split()
def run(final=True):
    ds.check()
    trials=[];scores=[];pairs=[];clusters=[]
    for case in ds.data():
        s=case['seed']
        f=home/'data'/f'{s}.json'
        if not final and not f.exists():continue
        d=json.loads(f.read_text())
        assert d['unchanged'] and d['seed']==s and d['header']==ds.header and d['direct']==ds.direct
        q=case['query'];queries=q['far']+q['old']+q['train']
        cell=dict(seed=s,variant=case['variant'])
        for arm in ('W','D','base','explicit'):
            if arm=='explicit':P=d['instruct']
            elif arm=='base':P=[d['baseline']]*2
            else:P=[d['fits'][arm+r]['pred'] for r in ('12','13')]
            far={};old=[];train=[]
            for x,(p1,p2) in zip(queries,zip(*P)):
                part='far' if x in q['far'] else 'old' if x in q['old'] else 'train'
                if part=='train' and (arm=='base' or x not in case['rows'][arm]):continue
                truth=''.join('AB'[ds.gold(x,k)] for k in (2,3))
                pred=''.join('AB'[int(b>a)] for a,b,_ in (p1,p2))
                top=''.join('AB'[d['targets'].index(t)] if t in d['targets'] else '?' for a,b,t in (p1,p2))
                row=dict(seed=s,arm=arm,part=part,question=x,pattern=ds.pattern(x),gold=truth,choice=pred,top=top,
                    R12=int(pred[0]==truth[0]),R13=int(pred[1]==truth[1]),both=int(pred==truth),
                    top12=int(top[0]==truth[0]),top13=int(top[1]==truth[1]),top_both=int(top==truth),
                    **{a:int(pred==a) for a in ('AA','AB','BA','BB')},
                    swap=int(pred!=truth and pred==truth[::-1]),tie12=int(p1[0]==p1[1]),tie13=int(p2[0]==p2[1]))
                trials.append(row)
                if part=='far':far[x]=row
                elif part=='old':old.append(row)
                else:train.append(row)
            def subset(tags):return [r for r in far.values() if r['pattern'] in tags]
            blocks={'novel':subset(ds.main),'matched':subset(ds.matched),'all':list(far.values())}
            if old:blocks['old']=old
            if train:blocks['train']=train
            blocks.update({tag:subset([tag]) for tag in ds.patterns})
            assert len(blocks['novel'])==24 and len(blocks['matched'])==48
            for split,rows in blocks.items():
                r=rates(s,arm,split,rows);scores.append(r)
                if split in ['train','matched','novel','old','abba']:
                    cell[arm+'_'+split]=100*r['both']/r['n']
            for ref in blocks['matched']:
                x=ref['question'];y=x[:-1]+x[0];alt=far[y]
                assert ref['gold']==alt['gold'] and alt['pattern'] in ds.main
                pairs.append(dict(seed=s,arm=arm,ref=x,new=y,gold=ref['gold'],before=ref['choice'],after=alt['choice'],
                    familiar=ref['both'],novel=alt['both'],stable=int(ref['choice']==alt['choice']),
                    retained=ref['both']*alt['both'],lost=ref['both']*(1-alt['both']),gained=(1-ref['both'])*alt['both']))
        cell['gain']=cell['D_novel']-cell['W_novel']
        cell['gap']=cell['D_matched']-cell['D_novel']
        clusters.append(cell)
    groups=defaultdict(list)
    for r in scores:groups[r['arm'],r['split']].append(r)
    means=[]
    for (arm,split),rs in groups.items():
        n=sum(r['n'] for r in rs)
        assert len(set(r['n'] for r in rs))==1
        means.append(dict(arm=arm,split=split,seeds=len(rs),n=n,hits=sum(r['both'] for r in rs),
                    **{key:100*sum(r[key] for r in rs)/n for key in cols}))
    n=len(clusters)
    if final:assert n==8
    rng=np.random.default_rng(12500)
    boot=rng.integers(0,n,size=(20000,n));signs=np.array(list(itertools.product((-1,1),repeat=n)))
    tests=[]
    for tag in ['gain','gap']:
        diff=np.array([r[tag] for r in clusters])
        lo,hi=np.percentile(diff[boot].mean(axis=1),[2.5,97.5])
        p=(np.abs((signs*diff).sum(axis=1))>=abs(diff.sum())-1e-8).mean()
        tests.append(dict(test=tag,n=n,mean=diff.mean(),low=lo,high=hi,p=p,positive=int(sum(diff>0)),zero=int(sum(diff==0)),negative=int(sum(diff<0))))
    a,b=sorted(tests,key=lambda r:r['p']);a['holm']=min(1.,a['p']*2);b['holm']=max(a['holm'],b['p'])
    for name,rows in [('questions',trials),('by_seed',scores),('paired',pairs),('clusters',clusters),('scores',means),('tests',tests)]:dump(name,rows)
    print('Seeds',n)
    for r in means:
        if r['split'] in ('novel','matched','old','train','abba','abca'):
            print(r['arm'],r['split'],r['hits'],r['n'],*[round(r[z],1) for z in ('both','R12','R13','top_both','AA','BB','swap')])
    for t in tests:print(t)
if __name__=='__main__':run('--final' in sys.argv)
