from study import *
def filtered(m,t,d):
    target=out/('filter-'+d.name[4:])
    if target.exists():return
    doc=json.loads(d.read_text())
    lines=[s for s in doc['text'].splitlines() if '提货代号是' in s]
    assert len(lines)==doc['n']
    context=t.encode('\n'.join(lines)+'\n')
    assert len(context)<=1536
    qs=[t.encode(f"\n查询库位{r['key']}的提货代号。只回答两个大写字母。<|im_end|>\n<|im_start|>assistant\n") for r in doc['rows']]
    predictions=evaluate(m,t,CLSV2Engine(),context,{},qs)
    data=dict(tokens=len(context),predictions=predictions,correct=sum(p==r['expected'] for p,r in zip(predictions,doc['rows'])))
    print(d.name,len(context),data['correct'],flush=True)
    target.write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':
    m,t=load()
    for d in sorted(out.glob('doc-*.json')):filtered(m,t,d)
    for seed in range(101,107):
        for n in [16,24]:
            run(m,t,4096,n,seed)
            filtered(m,t,out/f'doc-4096-{n}-{seed}.json')
    for seed in range(101,105):
        run(m,t,16384,32,seed)
        filtered(m,t,out/f'doc-16384-32-{seed}.json')
