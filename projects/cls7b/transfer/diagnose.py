from stats import *
xarms=['fw','long','supervised','shuffled','full']
def analyze_extra():
    trials=[];units=[];records=[]
    for line in (data_root/'extra.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((data_root/f).read_bytes()).hexdigest()==h
    for d in json.loads((data_root/'extra-cases.json').read_text()):
        task,seed=d['task'],d['seed']
        assert d==generate(task,seed)
        path=raw/f'extra-{task}-{seed}.json'
        if not path.exists():continue
        doc=json.loads(path.read_text())
        assert doc['unchanged'] and doc['seed']==seed and doc['task']==task
        r,u=collect(d,doc,xarms)
        trials+=r;units+=u
        for i,w in enumerate(doc['worlds']):
            z=w['details']
            records.append(dict(task=task,seed=seed,world=i,fw_steps=z['fw']['stats']['ttt_steps_run'],
                long_steps=z['long']['stats']['ttt_steps_run'],fw_clamps=z['fw']['stats']['ttt_trust_region_clamps'],
                long_clamps=z['long']['stats']['ttt_trust_region_clamps'],fw_s=z['fw']['adapt_s'],long_s=z['long']['adapt_s'],
                sup_s=z['supervised']['elapsed'],shuf_s=z['shuffled']['elapsed'],
                first_epoch=avg(z['supervised']['losses'][:4]),last_epoch=avg(z['supervised']['losses'][-4:]),peak=doc['peak']))
    table=aggregate(units,xarms)
    save('extra_trials',trials);save('extra_clusters',units);save('extra_fits',records);save('extra_scores',table)
    if '--final' in sys.argv:
        assert len(records)==36 and len(trials)==8640 and len(units)==270
    for task in tasks:
        for g in groups:
            tab=[r for r in table if r['task']==task and r['split']==g]
            if tab:print('extra',task,g,tab[0]['seeds'],[float(round(r['accuracy'],1)) for r in tab])
def diagnostic(file):
    if not (summary/(file+'trials.csv')).exists():return
    data=collections.defaultdict(list)
    for r in csv.DictReader((summary/(file+'trials.csv')).open(encoding='utf-8-sig')):
        key=(r['task'],int(r['seed']),r['method'],r['split'],int(r['world']))
        data[key].append(r)
    result=[]
    def score(r):return float(r['logit_b'])-float(r['logit_a'])
    def auc(x,y):
        return 100*avg(float(a>b)+.5*(a==b) for a in x for b in y)
    for (task,seed,arm,g,w),rows in data.items():
        if w:continue
        pair=data[task,seed,arm,g,1]
        assert all(r['triple']==s['triple'] and r['target']!=s['target'] for r,s in zip(rows,pair))
        world_aucs=[];cent=[];delta=[];bias=[];margins=[]
        for world,rs in enumerate([rows,pair]):
            cut=avg(score(r) for r in data[task,seed,arm,'seen',world])
            world_aucs.append(auc(*[[score(r) for r in rs if r['target']==c] for c in 'BA']))
            for r in rs:
                direction=1 if r['target']=='B' else -1
                a=(score(r)-cut)*direction
                cent.append(100*(float(a>0)+.5*(a==0)))
                bias.append(100*(r['choice']=='A'))
        for r,s in zip(rows,pair):
            diff=(score(r)-score(s))*(1 if r['target']=='B' else -1)
            delta.append(100*(float(diff>0)+.5*(diff==0)))
            margins.append(diff/2)
        result.append(dict(task=task,seed=seed,method=arm,split=g,auc=avg(world_aucs),centered=avg(cent),paired_direction=avg(delta),a_pct=avg(bias),margin=avg(margins)))
    save(file+'diagnostic_seeds',result)
    table=[]
    for task in tasks:
        for g in groups:
            for arm in (xarms if file else arms):
                arr=[r for r in result if r['task']==task and r['split']==g and r['method']==arm]
                if not arr:continue
                rec=dict(task=task,split=g,method=arm,seeds=len(arr))
                for k in ['auc','centered','paired_direction','a_pct','margin']:
                    rec[k],rec[k+'_lo'],rec[k+'_hi']=boot(r[k] for r in arr)
                table.append(rec)
    save(file+'diagnostics',table)
if __name__=='__main__':
    main()
    analyze_extra()
    diagnostic('')
    diagnostic('extra_')
