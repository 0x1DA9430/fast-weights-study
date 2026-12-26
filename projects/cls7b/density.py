from study import *
import hybrid_cls_v2.router as router
def test(m,t,seed,n):
    dst=out/f'density-{n}-{seed}.json'
    if dst.exists():return
    orig=json.loads((out/f'doc-4096-{n}-{seed}.json').read_text())
    text,ids,off,pairs,qs=case(t,4096,n,seed)
    assert orig['text']==text
    e=CLSV2Engine(CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m)))
    reg=e.prefill(m,torch.tensor([ids],device=device),source_text=text,offset_mapping=off,site_table=SiteTableExtractor().extract(text))
    sess=e.materialize_session(m,reg,device=device)
    ctx=reg.hippocampus_token_ids().tolist()
    ps=evaluate(m,t,e,ctx,sess.neocortex_adapters,qs)
    data=dict(seed=seed,n=n,stats=reg.meta,kept=t.decode(ctx),predictions=ps,correct=sum(p==b for p,(_,b) in zip(ps,pairs)))
    print(seed,n,data['correct'],reg.meta['noise_shed_ratio'],len(ctx),flush=True)
    dst.write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':
    m,t=load()
    for path in out.glob('doc-4096-*.json'):
        doc=json.loads(path.read_text())
        if doc['n']>=24:assert not any(router._detect_structural_noise_char_mask(doc['text']))
    router._detect_structural_noise_char_mask=lambda s:bytearray(len(s))
    for seed in range(101,107):
        for n in (8,16):test(m,t,seed,n)
