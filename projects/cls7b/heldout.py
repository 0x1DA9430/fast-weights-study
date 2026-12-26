from study import *
def build(t,seed):
    rng=random.Random(seed)
    keys=[i+j for i in string.ascii_uppercase for j in string.ascii_uppercase if len(t.encode(i+j))==1]
    keys=rng.sample(keys,32)
    vals=rng.sample(range(100000,1000000),64)
    events=[]
    for i,k in enumerate(keys):
        v=vals[i]
        events.append(rng.choice([f'库位{k}的提货编号是{v}。',f'库位{k}登记的提货编号为{v}。',f'请在库位{k}使用提货编号{v}。']))
        events.append(f'库位{k}的盘点编号是{vals[32+i]}。')
    rng.shuffle(events)
    body='<|im_start|>system\n请按档案查询六位提货编号，只输出数字。<|im_end|>\n<|im_start|>user\n以下是仓库档案。\n'
    filler=['请清点今日到货物料。','检查包装和标签日期。','仓库已经完成盘点。','当天交接记录放入文件柜。','收货后复查入库单。']
    for i,e in enumerate(events):
        pos=round(4096*(i+.5)/64)
        while len(t.encode(body))<pos-17:body+=rng.choice(filler)
        body+='\n'+e+'\n'
    text=t.decode(t.encode(body+''.join(rng.choices(filler,k=100)))[:4096])
    ids,off,_=bench._encode_with_offsets(t,text)
    assert len(ids)==4096 and all(text.count(str(v))==1 for v in vals)
    lines=[s for s in text.splitlines() if '提货' in s and '库位' in s]
    sel=t.encode('\n'.join(lines)+'\n')
    assert len(lines)==32 and len(sel)<=1536
    qs=[t.encode(f'\n问题：库位{k}的提货编号是什么？只回答六位数字。<|im_end|>\n<|im_start|>assistant\n') for k in keys]
    assert len(set(map(len,qs)))==1
    return text,ids,off,keys,vals,qs,sel
@torch.no_grad()
def predict(m,t,eng,ctx,ad,qs):
    res=[]
    with eng.neocortex.apply_adapters(m,ad):
        if ctx:
            prefix=m(input_ids=torch.tensor([ctx],device=device),use_cache=True,logits_to_keep=1).past_key_values
        for i in range(0,len(qs),8):
            past=copy.deepcopy(prefix) if ctx else None
            if ctx:past.batch_repeat_interleave(8)
            x=torch.tensor(qs[i:i+8],device=device)
            pred=[]
            for j in range(7):
                y=m(input_ids=x,past_key_values=past,use_cache=True,logits_to_keep=1)
                past=y.past_key_values
                x=y.logits[:,-1].argmax(-1,keepdim=True)
                pred.append(x)
                del y
            for ids in torch.cat(pred,1).tolist():
                end=next((i for i,k in enumerate(ids) if k in (151643,151645)),7)
                res.append(dict(answer=t.decode(ids[:end]),ended=end!=7))
            del past
    return res
def test(m,t,seed):
    path=out/f'heldout-{seed}.json'
    if path.exists():return
    txt,ids,off,keys,vals,qs,sel=build(t,seed)
    eng=CLSV2Engine(CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m)))
    reg=eng.prefill(m,torch.tensor([ids],device=device),source_text=txt,offset_mapping=off,site_table=SiteTableExtractor().extract(txt))
    sess=eng.materialize_session(m,reg,device=device)
    kept=reg.hippocampus_token_ids().tolist()
    rows=[dict(key=k,expected=str(vals[i]),decoy=str(vals[i+32]),retained=str(vals[i]) in t.decode(kept),flag=bool(reg.spill_summary([k]).should_escalate_to_ol)) for i,k in enumerate(keys)]
    for name,ctx,ad in [('full',ids,{}),('cls',kept,sess.neocortex_adapters),('filter',sel,{})]:
        for r,p in zip(rows,predict(m,t,eng,ctx,ad,qs)):
            r[name]=dict(**p,ok=p['ended'] and p['answer']==r['expected'])
        print(seed,name,len(ctx),sum(r[name]['ok'] for r in rows),flush=True)
    path.write_text(json.dumps(dict(seed=seed,text=txt,kept_text=t.decode(kept),filter_text=t.decode(sel),rows=rows),ensure_ascii=False))
if __name__=='__main__':
    m,t=load()
    for seed in range(701,705):test(m,t,seed)
