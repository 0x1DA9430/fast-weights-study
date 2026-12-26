from analysis import *
hold=[];formats=[];compare=[]
for path in sorted(src.glob('heldout-*.json')):
    d=read(path)
    for r in d['rows']:
        hold.append(dict(seed=d['seed'],key=r['key'],expected=r['expected'],decoy=r['decoy'],retained=r['retained'],flag=r['flag'],
                 **{name+'_'+k:r[name][k] for name in ('cls','full','filter') for k in ('answer','ok','ended')}))
for seed in range(101,105):
    d=read(src/f'doc-16384-32-{seed}.json')
    formats.append(dict(seed=seed,style='original',cls=d['arms']['cls']['correct'],full=d['arms']['full']['correct'],
        kept=d['arms']['cls']['tokens'],shed=d['meta']['noise_shed_ratio'],flag=sum(r['cls']['flag'] for r in d['rows']),
        retained=sum(r['cls']['kept'] for r in d['rows']),pre=d['prefill_s']))
    for mode in ['short','flat','unmasked','rescue']:
        p=src/f'format-{mode}-{seed}.json'
        if not p.exists():continue
        other=read(p)
        assert d['text'].replace('\n','')==other['text'].replace('\n','')
        assert all(a['expected']==b['expected'] for a,b in zip(d['rows'],other['rows']))
        formats.append(dict(seed=seed,style=mode,cls=other['cls'],full=other['full'],
            kept=other['stats']['hippocampus_valid_tokens'],shed=other['stats']['noise_shed_ratio'],flag=sum(r['flag'] for r in other['rows']),
            retained=sum(r['retained'] for r in other['rows']),pre=other['prefill_s']))
for seed in range(101,107):
    source=read(src/f'doc-4096-96-{seed}.json')
    for step in (1,0):
        p=src/f'profile-{seed}-{step}.json'
        if not p.exists():continue
        other=read(p)
        for r,pred in zip(source['rows'],other['pred']):
            compare.append(dict(seed=seed,steps=step,key=r['key'],expected=r['expected'],single=pred,batch=r['cls']['answer'],
                                match=pred==r['cls']['answer'],single_ok=pred==r['expected'],batch_ok=r['cls']['ok']))
for name,data in [('holdout',hold),('linebreaks',formats),('single',compare)]:dump(name,data)
for step in [1,0]:
    g=[r for r in compare if r['steps']==step]
    if g:print('official',step,len(g),sum(r['single_ok'] for r in g),sum(r['match'] for r in g),sum(r['single_ok']!=r['batch_ok'] for r in g))
if hold:
    print('heldout',len(hold),[sum(r[a+'_ok'] for r in hold) for a in ('cls','full','filter')],'retained',sum(r['retained'] for r in hold),'of errors missing',sum(not r['cls_ok'] and not r['retained'] for r in hold),'decoy',sum(r['cls_answer']==r['decoy'] for r in hold),'flags',sum(r['flag'] for r in hold))
for mode in ['original','short','flat','unmasked','rescue']:
    g=[r for r in formats if r['style']==mode]
    if g:print(mode,len(g),{k:round(sum(r[k] for r in g)/(len(g) if k in ('shed','pre','kept') else 1),4) for k in ['cls','full','kept','shed','flag','retained','pre']})
if '--final' in sys.argv:assert len(hold)==128 and len(compare)==1152 and len(formats)==20
density=[]
for doc in docstats:
    if doc['length']!=4096:continue
    n=doc['records'];seed=doc['seed']
    orig=read(src/f'doc-4096-{n}-{seed}.json')
    if n<24:
        file=src/f'density-{n}-{seed}.json'
        if not file.exists():continue
        alt=read(file)
        assert alt['correct']==sum(a==r['expected'] for a,r in zip(alt['predictions'],orig['rows']))
        accurate=alt['correct']
    else:
        assert orig['meta']['noise_shed_ratio']==0
        accurate=doc['cls']
    density.append(dict(seed=seed,n=n,shed=orig['meta']['noise_shed_ratio'],cls=doc['cls'],unmasked=accurate,rerun=n<24))
dump('density',density)
for n in [8,16,24,32,96]:
    g=[r for r in density if r['n']==n]
    if g:print('density',n,len(g),round(st.mean(r['shed'] for r in g),4),sum(r['cls'] for r in g),sum(r['unmasked'] for r in g))
if '--final' in sys.argv:assert len(density)==30
if len(formats)==20:
    sample=[]
    for seed in range(101,105):
        d=read(src/f'doc-16384-32-{seed}.json')
        f,s,u,h=[read(src/f'format-{mode}-{seed}.json')['rows'] for mode in ('flat','short','unmasked','rescue')]
        for i,r in enumerate(d['rows']):
            assert not f[i]['retained']
            sample.append(dict(k=r['key'],s=seed,v=r['expected'],line='库位'+r['key']+'的提货代号是'+r['expected']+'。',
                               a=[f[i]['full'],f[i]['cls'],r['cls']['answer'],s[i]['cls'],u[i]['cls'],h[i]['cls']],
                               kept=False,pair=False,flag=f[i]['flag'],pos=round(100*r['position'],1)))
    (dest/'format-display.json').write_text(json.dumps(sample,ensure_ascii=False,separators=(',',':')).replace('<',chr(92)+'u003c'))
