from run7b import *
import random,string,copy,dataclasses,statistics
from contextlib import nullcontext
from hybrid_cls_v2.hippocampus import HippocampusEpisodicStore
out=root/'outputs/cls-study'
def case(t,length,n,seed):
    rng=random.Random(seed)
    codes=[i+j for i in string.ascii_uppercase for j in string.ascii_uppercase if len(t.encode(i+j))==1]
    items=rng.sample(codes,192)
    pairs=list(zip(items[:96],items[96:]))[:n]
    head='<|im_start|>system\n请查阅资料，直接回答提货代号。<|im_end|>\n<|im_start|>user\n以下为仓库记录。\n'
    fillers=['收货员检查了纸箱的封口。','今日例行清点已完成。','叉车已停在指定区域。','出库单交给值班员。','保管员复查了货架。','班组核对了到货日期。','物料已分类入库。','昨日交接记录已归档。']
    lines=[rng.choice(fillers) for _ in range(length//5)]
    sections=[head]; k=0
    for i,(a,b) in enumerate(pairs):
        target=int(length*(i+rng.uniform(.35,.65))/n)
        fact=f'库位{a}的提货代号是{b}。\n'
        end=len(t.encode(''.join(sections)))
        while end+len(t.encode(lines[k]))<target-6:
            sections.append(lines[k]);end+=len(t.encode(lines[k]));k+=1
        sections.append('\n'+fact)
    ids=t.encode(''.join(sections)+''.join(lines[k:]))[:length]
    text=t.decode(ids)
    ids,offsets,_=bench._encode_with_offsets(t,text)
    assert len(ids)==length and all(text.count(a)==1 and text.count(b)==1 for a,b in pairs)
    queries=[t.encode(f'\n查询库位{a}的提货代号。只回答两个大写字母。<|im_end|>\n<|im_start|>assistant\n') for a,b in pairs]
    assert len(set(map(len,queries)))==1
    return text,ids,offsets,pairs,queries

@torch.no_grad()
def evaluate(m,t,eng,context,adapters,queries):
    preds=[]
    with eng.neocortex.apply_adapters(m,adapters,scale=1.0):
        cache=None
        if context:
            y=m(input_ids=torch.tensor([context],device=device),use_cache=True,logits_to_keep=1)
            cache=y.past_key_values
            del y
        batch=2 if len(context)>8192 else 8
        for i in range(0,len(queries),batch):
            q=queries[i:i+batch]
            past=None
            if cache is not None:
                past=copy.deepcopy(cache)
                past.batch_repeat_interleave(len(q))
            y=m(input_ids=torch.tensor(q,device=device),past_key_values=past,use_cache=True,logits_to_keep=1)
            preds.extend(y.logits[:,-1].argmax(-1).tolist())
            del past,y
    return [t.decode([v]) for v in preds]

def run(m,t,L,n,seed):
    dst=out/f'doc-{L}-{n}-{seed}.json'
    if dst.exists():return
    text,ids,off,pairs,qs=case(t,L,n,seed)
    cfg=CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m))
    eng=CLSV2Engine(cfg)
    x=torch.tensor([ids],device=device)
    site=SiteTableExtractor().extract(text)
    got={}
    fn=eng.router.route
    def capture(*args,**kwargs):
        got['profile']=fn(*args,**kwargs)
        return got['profile']
    eng.router.route=capture
    torch.cuda.reset_peak_memory_stats()
    start=sync()
    reg=eng.prefill(m,x,source_text=text,offset_mapping=off,site_table=site)
    pre=sync()-start
    sess=eng.materialize_session(m,reg,device=device)
    mat=sync()-start-pre
    peak=torch.cuda.max_memory_allocated()/2**30
    adapt=sess.neocortex_adapters
    selected=reg.hippocampus_token_ids().tolist()
    rows=[dict(key=a,expected=b,position=round(ids.index(t.encode(b)[0])/L,5)) for a,b in pairs]
    info={}
    def arm(name,ctx,ad,pack=None):
        pred=evaluate(m,t,eng,ctx,ad,qs)
        raw=t.decode(ctx)
        for r,p in zip(rows,pred):
            r[name]=dict(answer=p,ok=p==r['expected'],kept=r['expected'] in raw,
                pair=('库位'+r['key']+'的提货代号是'+r['expected']) in raw,
                flag=bool(pack.spill_boundary.evaluate(query_symbols=[r['key']]).should_escalate_to_ol) if pack else False)
        info[name]=dict(tokens=len(ctx),correct=sum(r[name]['ok'] for r in rows))
    arm('cls',selected,adapt,reg.hippocampus)
    actual=eng.query(m,sess,torch.tensor([qs[0]],device=device),query_symbols=[pairs[0][0]])
    check=t.decode([actual.logits[0,-1].argmax().item()])
    del actual
    arm('full',ids,{})
    arm('tail',ids[-len(selected):] if selected else [],{})
    arm('kept',selected,{})
    arm('fast',[],adapt)
    arm('empty',[],{})
    for cap,spans,name in [(1536,48,'spans'),(3072,24,'tokens'),(3072,48,'both')]:
        store=HippocampusEpisodicStore(dataclasses.replace(cfg,max_hippocampus_tokens=cap,max_episodic_spans=spans))
        packed,stats=store.select_and_pack(x,got['profile'],m.config.vocab_size)
        arm(name,packed.active_tokens().tolist(),adapt,packed)
        info[name]['spans']=stats['retained_spans']
    data=dict(length=L,n=n,seed=seed,text=text,rows=rows,arms=info,meta=reg.meta,sites=len(site),
        prefill_s=pre,materialize_s=mat,peak_GiB=peak,register_bytes=reg.exact_bytes(),session_kv_bytes=sess.session_kv_bytes(),
        adapter_bytes=sum(u.numel()*u.element_size() for mats in adapt.values() for u in mats),
        official_first=check,match=check==rows[0]['cls']['answer'])
    dst.write_text(json.dumps(data,ensure_ascii=False))
    print(L,n,seed,'s',round(sync()-start,1),'match',data['match'],{a:v['correct'] for a,v in info.items()},flush=True)

if __name__=='__main__':
    m,t=load()
    for seed in range(101,107):
        for n in [8,32,96]:run(m,t,4096,n,seed)
