"""128K streaming compression. No full-context forward or fallback."""
from run7b import *
def run():
    m,t=load()
    size=131072
    source,facts=make_case(t,size)
    extra=[('金桂',None,'971356'),('云岭',None,'846207'),('紫藤',None,'453168')]
    for i,(name,key,code) in reversed(list(enumerate(extra))):
        pos=source.index('\n',int(len(source)*(.2+.3*i)))
        source=source[:pos]+f'\n另请注意，{name}仓库的提货编号已经更新为{code}，交接时请核对。'+source[pos:]
    source=t.decode(t.encode(source,add_special_tokens=False)[:size])
    ids,offsets,mode=bench._encode_with_offsets(t,source)
    assert len(ids)==size and all(source.count(c)==1 for _,_,c in facts+extra)
    sites=SiteTableExtractor().extract(source)
    engine=CLSV2Engine(CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m)))
    print('Streaming',len(ids),'sites',len(sites),flush=True)
    torch.cuda.reset_peak_memory_stats()
    start=sync()
    reg=engine.prefill(m,torch.tensor([ids],device=device),source_text=source,offset_mapping=offsets,site_table=sites)
    pre=sync()-start
    sess=engine.materialize_session(m,reg,device=device)
    mat=sync()-start-pre
    rows=[]
    for name,key,code in facts+extra:
        symbol=key+'_PICKUP_CODE' if key else name
        label=f'（{symbol}）' if key else ''
        q=f'\n问题：{name}仓库{label}的提货编号是什么？只输出六位数字。<|im_end|>\n<|im_start|>assistant\n'
        res=decode(m,t,None,q,engine,sess,symbol)
        row=dict(name=name,symbol=symbol,kind='structured' if key else 'prose',expected=code,q=q,compressed=res,
                 compressed_ok=res['answer']==code,retained=reg.contains_text_span(code,tokenizer=t))
        rows.append(row)
        print(row,flush=True)
    data=dict(model=modeldir.name,precision='BF16',context_tokens=len(ids),chunk_size=256,register_bytes=reg.exact_bytes(),
              session_kv_bytes=sess.session_kv_bytes(),prefill_s=pre,materialize_s=mat,cls_peak_GiB=torch.cuda.max_memory_allocated()/2**30,
              stats=reg.meta,rows=rows)
    (output/'qa-131072.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print('128K',pre,mat,reg.exact_bytes(),sess.session_kv_bytes(),data['cls_peak_GiB'],flush=True)
if __name__=='__main__':run()
