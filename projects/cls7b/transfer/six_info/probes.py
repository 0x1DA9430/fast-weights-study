"""Post-hoc paired diagnoses. All four outcomes correspond to already collected queries."""
from analysis import *
def probe(mat,docs):
    # Column one: frozen prompts with unflipped labels. Column two: exact label swap.
    # Row one: original mapping fitted. Row two: opposite mapping fitted.
    # Count which orientation is selected for each test input with all four settings.
    rows=[];summary=[]
    for doc in docs:
        a,s=doc['arm'],doc['seed'];w0,w1=doc['worlds']
        d=next(d for d in data() if d['seed']==s)
        patterns=collections.Counter()
        for i,(x,b) in enumerate(d['tests']['far']):
            def decision(w,cat):
                l,r,_=w[cat][i]
                return int((r>l)==b)
            values=[decision(w0,'good'),decision(w0,'bad'),decision(w1,'bad'),decision(w1,'good')]
            pat={(1,1,0,0):'weights',(1,0,1,0):'context',(1,1,1,1):'fixed',(0,0,0,0):'fixed'}.get(tuple(values),'other')
            patterns[pat]+=1
        rows.append(dict(seed=s,arm=a,**{k:patterns[k] for k in ['weights','context','fixed','other']}))
    for j,a in enumerate(arms):
        sub=[r for r in rows if r['arm']==a]
        rec=dict(arm=a,n=len(sub))
        for k in ['weights','context','fixed','other']:rec[k]=sum(v[k] for v in sub)
        assert sum(rec[k] for k in ['weights','context','fixed','other'])==len(sub)*16
        for k,x in [('support',mat('good')[:,j]-mat('bad')[:,j]),('mapping',mat('good')[:,j]+mat('bad')[:,j]-100),('bare_gain',mat('matched')[:,j]-mat('far')[:,j])]:
            rec[k],rec[k+'_lo'],rec[k+'_hi']=stats(x)
        summary.append(rec)
    save('patterns',rows);save('pattern_summary',summary)
    tokens=[]
    for a in arms:
        for split in ['far','matched','good','bad','frozen']:
            ids=collections.Counter()
            for z in docs:
                if z['arm']!=a:continue
                for w in z['worlds']:
                    ids.update(v[2] for v in (w[split] if split!='far' else w['pred'][32:]))
            assert sum(ids.values())==32*summary[0]['n']
            tokens.append(dict(arm=a,split=split,n=sum(ids.values()),top_A=ids[362],top_B=ids[425],question=ids[937],question_newline=ids[17607],other=sum(n for i,n in ids.items() if i not in [362,425,937,17607])))
    save('top_tokens',tokens)
    return summary
if __name__=='__main__':
    *_,mat,docs=run('--final' in sys.argv)
    probe(mat,docs)
