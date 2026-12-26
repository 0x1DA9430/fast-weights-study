"""Exploratory diagnostics, decided after the first four seeds. See diagnostics.md."""
from four_score import ds,home,json,dump
def diag():
    rows=[];extra=[]
    for case in ds.data():
        s=case['seed'];doc=json.loads((home/'data'/f'{s}.json').read_text())
        qs=sum(case['query'].values(),[])
        for arm in ('W','D','base','explicit'):
            v=doc['instruct'] if arm=='explicit' else [doc['baseline']]*2 if arm=='base' else [doc['fits'][arm+k]['pred'] for k in ('12','13')]
            diffs={q:(x[1]-x[0],y[1]-y[0]) for q,x,y in zip(qs,*v)}
            def guess(q,equal=False):
                return ''.join('B' if val>0 or (equal and val==0) else 'A' for val in diffs[q])
            def right(q,equal=False):
                return guess(q,equal)==''.join('AB'[ds.gold(q,k)] for k in (2,3))
            for split,tag in [('novel','aaba'),('matched','aabc')]:
                for q in case['query']['far']:
                    if ds.pattern(q)!=tag:continue
                    a,b,c,d=q.split();other=' '.join([a,c,b,d])
                    assert ds.pattern(other) in ('abaa','abac')
                    p,r=guess(q),guess(other)
                    f=diffs[q];g=diffs[other]
                    rows.append(dict(seed=s,arm=arm,split=split,x=q,y=other,pred_x=p,pred_y=r,
                        same=int(p==r),R12=int(p[0]=='B' and r[0]=='A'),R13=int(p[1]=='A' and r[1]=='B'),
                        all_four=int(p=='BA' and r=='AB'),all_four_tieB=int(right(q,True) and right(other,True)),
                        both_tieB=int(right(q,True))+int(right(other,True)),direction12=int(f[0]>g[0]),direction13=int(f[1]<g[1]),
                        equal12=int(f[0]==g[0]),equal13=int(f[1]==g[1])))
            if arm in ['W','D']:
                for label,subset in [('common42',case['rows'][arm][:42]),('extra6',case['rows'][arm][42:]),('abca6',case['rows']['D'][42:])]:
                    extra.append(dict(seed=s,arm=arm,block=label,count=len(subset),hits=sum(right(q) for q in subset)))
    dump('swap',rows);dump('fitting',extra)
    for arm in ['W','D','base','explicit']:
        for split in ['novel','matched']:
            sub=[r for r in rows if r['arm']==arm and r['split']==split]
            print(arm,split,len(sub),{k:sum(r[k] for r in sub) for k in list(sub[0])[7:]})
    for arm in ['W','D']:
        for block in ['common42','extra6','abca6']:
            z=[r for r in extra if r['arm']==arm and r['block']==block]
            print(arm,block,sum(r['hits'] for r in z),sum(r['count'] for r in z))
if __name__=='__main__':diag()
