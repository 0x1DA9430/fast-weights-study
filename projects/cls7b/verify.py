"""Independent single-query check and synchronized timing for 96 facts in 4K."""
from study import *
def profile(m,t,seed,steps):
    path=out/f'profile-{seed}-{steps}.json'
    if path.exists():return
    original=json.loads((out/f'doc-4096-96-{seed}.json').read_text())
    text,ids,offsets,pairs,qs=case(t,4096,96,seed)
    assert text==original['text']
    cfg=CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m),ttt_steps=steps)
    eng=CLSV2Engine(cfg)
    elapsed={}
    def timed(obj,name):
        fn=getattr(obj,name)
        def call(*a,**kw):
            start=sync()
            y=fn(*a,**kw)
            elapsed[name]=sync()-start
            return y
        setattr(obj,name,call)
    for obj,name in [(eng.router,'route'),(eng.neocortex,'prefill'),(eng.hippocampus,'select_and_pack')]:timed(obj,name)
    x=torch.tensor([ids],device=device)
    torch.cuda.reset_peak_memory_stats()
    before=sync()
    reg=eng.prefill(m,x,source_text=text,offset_mapping=offsets,site_table=SiteTableExtractor().extract(text))
    elapsed['total']=sync()-before
    sess=eng.materialize_session(m,reg,device=device)
    elapsed['session']=sync()-before-elapsed['total']
    peak=torch.cuda.max_memory_allocated()/2**30
    preds=[];lat=[]
    for r,q in zip(original['rows'],qs):
        x=torch.tensor([q],device=device)
        start=sync()
        result=eng.query(m,sess,x,query_symbols=[r['key']])
        lat.append((sync()-start)*1000)
        assert result.used_session_kv_cache
        preds.append(t.decode([result.logits[0,-1].argmax().item()]))
        del result
    data=dict(seed=seed,steps=steps,ttt_run=reg.meta['ttt_steps_run'],seconds=elapsed,peak=peak,pred=preds,latency_ms=lat,
        correct=sum(p==r['expected'] for r,p in zip(original['rows'],preds)),
        agreement=sum(p==r['cls']['answer'] for r,p in zip(original['rows'],preds)))
    print(seed,steps,elapsed,peak,data['correct'],data['agreement'],flush=True)
    path.write_text(json.dumps(data,ensure_ascii=False))
if __name__=='__main__':
    m,t=load()
    with torch.no_grad():m(input_ids=torch.tensor([[1,2,3]],device=device))
    for seed in range(101,107):
        for steps in ([1,0] if seed%2 else [0,1]):profile(m,t,seed,steps)
