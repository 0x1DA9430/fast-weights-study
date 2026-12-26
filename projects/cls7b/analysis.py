from pathlib import Path
import csv,json,itertools,statistics as st,collections as co,sys,math
base=Path(__file__).resolve().parent
src=base.parent.parent/'outputs/cls-study' if not (base/'data').exists() else base/'data'
dest=src/'summary'
dest.mkdir(exist_ok=True)
arms=['full','cls','kept','fast','tail','empty','filter','spans','tokens','both']
keys=[(4096,n) for n in [8,16,24,32,96]]+[(16384,32)]
read=lambda p:json.loads(p.read_text())
def bci(values):
    v=list(values)
    n=len(v)
    # Exact enumeration of the empirical cluster bootstrap over documents
    x=sorted(sum(g)/n for g in itertools.product(v,repeat=n))
    return (round(st.mean(v),3),round(x[int(.025*len(x))],3),round(x[math.ceil(.975*len(x))-1],3))
def dump(name,records):
    if not records:return
    with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
groups=co.defaultdict(list)
flat=[];viz=co.defaultdict(list);scores=[];contrasts=[];diag=[];profiles=[];docstats=[]
for L,n in keys:
    for file in sorted(src.glob(f'doc-{L}-{n}-*.json')):
        d=read(file);rows=d['rows'];seed=d['seed']
        assert len(rows)==n and d['length']==L and d['n']==n
        filt=src/('filter-'+file.name[4:])
        if not filt.exists():continue
        f=read(filt)
        d['arms']['filter']=dict(tokens=f['tokens'],correct=f['correct'])
        assert len(f['predictions'])==n
        for r,p in zip(rows,f['predictions']):
            r['filter']=dict(answer=p,ok=p==r['expected'])
            line='库位'+r['key']+'的提货代号是'+r['expected']+'。'
            assert d['text'].count(line)==1
            flat.append(dict(length=L,records=n,seed=seed,key=r['key'],expected=r['expected'],position=r['position'],
                pair_retained=r['cls']['pair'],value_retained=r['cls']['kept'],escalated=r['cls']['flag'],**{a:r[a]['answer'] for a in arms}))
            viz[f'{L}-{n}'].append(dict(k=r['key'],s=seed,v=r['expected'],a=[r[a]['answer'] for a in arms],pos=round(100*r['position'],1),line=line,
                                      kept=r['cls']['kept'],pair=r['cls']['pair'],flag=r['cls']['flag']))
        for a in arms:assert sum(r[a]['ok'] for r in rows)==d['arms'][a]['correct']
        groups[L,n].append(d)
        docstats.append(dict(length=L,records=n,seed=seed,prefill_s=d['prefill_s'],session_s=d['materialize_s'],peak=d['peak_GiB'],register=d['register_bytes'],kv=d['session_kv_bytes'],adapters=d['adapter_bytes'],selected_spans=d['meta']['retained_spans'],training_steps=d['meta']['ttt_steps_run'],first_match=d['match'],**{a:d['arms'][a]['correct'] for a in arms}))
for (L,n),docs in groups.items():
    rr=[r for d in docs for r in d['rows']]
    for a in arms:
        counts=[d['arms'][a]['correct'] for d in docs]
        avg,lo,hi=bci(c*100/n for c in counts)
        scores.append(dict(length=L,records=n,condition=a,documents=len(docs),questions=len(rr),correct=sum(counts),accuracy_pct=avg,
                      ci_lo=lo,ci_hi=hi,min_pct=round(min(counts)*100/n,2),max_pct=round(max(counts)*100/n,2),
                      avg_text_tokens=round(st.mean(d['arms'][a]['tokens'] for d in docs),1)))
        if a!='cls':
            diff,lo,hi=bci((c-d['arms']['cls']['correct'])*100/n for c,d in zip(counts,docs))
            contrasts.append(dict(length=L,records=n,condition=a,minus_cls_pp=diff,paired_lo=lo,paired_hi=hi,
                wins=sum(r[a]['ok'] and not r['cls']['ok'] for r in rr),losses=sum(not r[a]['ok'] and r['cls']['ok'] for r in rr)))
    c=[r['cls'] for r in rr]
    diag.append(dict(length=L,records=n,q=len(c),correct=sum(z['ok'] for z in c),evicted=sum(not z['kept'] for z in c),
        missing_and_wrong=sum(not z['ok'] and not z['kept'] for z in c),kept_wrong=sum(not z['ok'] and z['kept'] for z in c),
        intact=sum(z['pair'] for z in c),intact_correct=sum(z['pair'] and z['ok'] for z in c),
        escalations=sum(z['flag'] for z in c),unflagged_wrong=sum(not z['ok'] and not z['flag'] for z in c),
        wrong_given_full_correct=sum(not r['cls']['ok'] and r['full']['ok'] for r in rr),
        cls_kept_different=sum(r['cls']['answer']!=r['kept']['answer'] for r in rr)))
    print(L,n,len(docs),[s['accuracy_pct'] for s in scores[-10:]],diag[-1])
if (16384,32) in groups:
    diffs=[]
    for d in groups[16384,32]:
        e=next(a for a in groups[4096,32] if a['seed']==d['seed'])
        assert [(r['key'],r['expected']) for r in d['rows']]==[(r['key'],r['expected']) for r in e['rows']]
        diffs.append((e['arms']['cls']['correct'],d['arms']['cls']['correct']))
    print('4K vs 16K',diffs,bci(100*(b-a)/32 for a,b in diffs))
for file in sorted(src.glob('profile-*.json')):
    p=read(file);profiles.append(dict(seed=p['seed'],steps=p['steps'],ttt_run=p['ttt_run'],correct=p['correct'],agree=p['agreement'],peak=p['peak'],median_ms=st.median(p['latency_ms']),**p['seconds']))
for step in [0,1]:
    g=[p for p in profiles if p['steps']==step]
    if g:print('TTT',step,len(g),{k:round(st.median(p[k] for p in g),4) for k in g[0]},sum(p['correct'] for p in g),sum(p['agree'] for p in g))
for name,data in [('queries',flat),('scores',scores),('paired',contrasts),('diagnostics',diag),('documents',docstats),('profiles',profiles)]:dump(name,data)
if '--final' in sys.argv:
    assert len(flat)==1184 and len(docstats)==34 and len(profiles)==12
    assert all(p['first_match'] for p in docstats)
    print('OK',len(flat),len(docstats))
(dest/'display.json').write_text(json.dumps(viz,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c'))
