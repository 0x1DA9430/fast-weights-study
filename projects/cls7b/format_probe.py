from study import *
import re
from hybrid_cls_v2.router import _detect_structural_noise_char_mask as mask
def probe(m,t,seed,style):
    path=out/f'format-{style}-{seed}.json'
    if path.exists():return
    doc=json.loads((out/f'doc-16384-32-{seed}.json').read_text())
    orig,oldids,_,pairs,qs=case(t,16384,32,seed)
    assert orig==doc['text']
    text=re.sub('。(?!\\n)','。\n',orig) if style=='short' else orig.replace('。\n','。')
    if style in ('unmasked','rescue'):
        if style=='unmasked':text=orig
        import hybrid_cls_v2.router as router
        router._detect_structural_noise_char_mask=lambda content:bytearray(len(content))
    assert text.replace('\n','')==orig.replace('\n','')
    ids,off,_=bench._encode_with_offsets(t,text)
    assert len(ids)==len(oldids)==16384
    assert all(ids.index(t.encode(b)[0])==oldids.index(t.encode(b)[0]) for a,b in pairs)
    e=CLSV2Engine(CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m)))
    start=sync()
    reg=e.prefill(m,torch.tensor([ids],device=device),source_text=text,offset_mapping=off,site_table=SiteTableExtractor().extract(text))
    pre=sync()-start
    sess=e.materialize_session(m,reg,device=device)
    ctx=reg.hippocampus_token_ids().tolist()
    cls=evaluate(m,t,e,ctx,sess.neocortex_adapters,qs)
    if style=='rescue':
        flat=json.loads((out/f'format-flat-{seed}.json').read_text())
        assert text==flat['text']
        full=[r['full'] for r in flat['rows']]
    elif style=='unmasked':full=[r['full']['answer'] for r in doc['rows']]
    else:full=evaluate(m,t,e,ids,{},qs)
    rows=[dict(key=k,expected=b,cls=p,full=q,retained=b in t.decode(ctx),flag=bool(reg.spill_summary([k]).should_escalate_to_ol)) for (k,b),p,q in zip(pairs,cls,full)]
    data=dict(seed=seed,style=style,tokens=len(ids),text=text,kept_text=t.decode(ctx),stats=reg.meta,prefill_s=pre,
              masked_chars=sum(mask(text)),rows=rows,cls=sum(r['cls']==r['expected'] for r in rows),full=sum(r['full']==r['expected'] for r in rows))
    print(seed,style,data['cls'],data['full'],reg.meta['noise_shed_ratio'],len(ctx),round(pre,2),flush=True)
    path.write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':
    m,t=load()
    for seed in range(101,105):
        for style in ['flat','short']:probe(m,t,seed,style)
    for seed in range(101,105):probe(m,t,seed,'unmasked')
    for seed in range(101,105):probe(m,t,seed,'rescue')
