"""Local BF16 Hybrid CLS-v2 benchmark and matched closed-book retrieval test."""
import argparse, gc, json, os, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from hybrid_cls_v2 import CLSV2Engine, CLSV2Config, SiteTableExtractor
sys.path.insert(0,str(Path(__file__).resolve().parent/'benchmarks'))
import reproduce_o1_kvcache as bench
root=Path.home()/'ai'
modeldir=root/'models/Qwen2.5-7B-Instruct'
output=root/'outputs/cls7b'
device=torch.device('cuda:0')

def sync():
    torch.cuda.synchronize()
    return time.perf_counter()

def load():
    torch.manual_seed(42)
    tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True)
    t=sync()
    model=AutoModelForCausalLM.from_pretrained(modeldir,local_files_only=True,
        use_safetensors=True,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
    model.requires_grad_(False)
    print('Model:',model.config.model_type,model.num_parameters(),model.dtype,model.device,'load seconds',round(sync()-t,2),
          'allocated GiB',round(torch.cuda.memory_allocated()/2**30,2),flush=True)
    return model,tok

def bench_run(model,tok,lengths,chunk):
    bench.load_gpu_model=lambda **kw:(model,tok,modeldir.name+' BF16')
    def config(**kw):
        kw['chunk_size']=chunk
        return CLSV2Config(**kw)
    bench.CLSV2Config=config
    path=output/('benchmark-'+lengths.replace(',','-')+('' if chunk==256 else f'-chunk{chunk}')+'.json')
    return bench.main(['--mode','gpu','--model-id',str(modeldir),'--model-revision','local',
        '--no-load-in-4bit','--lengths',lengths,'--output',str(path)])

def make_case(tok,size):
    facts=[('青岚','QINGLAN','718462'),('松柏','SONGBAI','305879'),('白鹭','BAILU','624913')]
    prefix='<|im_start|>system\n你是资料查询助手。请根据档案作答，只输出六位数字。<|im_end|>\n<|im_start|>user\n以下是仓库档案。\n'
    lines=['仓库按日记录入库、复核和出库情况，交接时检查标签。','货架由值班员核对，物料按区域存放，库存清单每周归档。','当天完成封箱和打包后，请把发货记录交给组长。']
    body=''.join(f'第{i}条：{lines[i%len(lines)]}\n' for i in range(size//10))
    ids=tok.encode(body,add_special_tokens=False)
    text=prefix; last=0
    for frac,(name,key,code) in zip((.1,.5,.9),facts):
        end=int((size-170)*frac)
        text+=tok.decode(ids[last:end])+f'\n# {name}仓库的提货编号\n{key}_PICKUP_CODE = "{code}"\n\n'
        last=end
    rem=size-len(tok.encode(text,add_special_tokens=False))
    text+=tok.decode(ids[last:last+rem])
    return text,facts

@torch.no_grad()
def decode(model,tok,prefix,q,engine=None,sess=None,sym=None):
    qids=tok.encode(q,add_special_tokens=False)
    begin=sync();generated=[];escalated=False;used=False
    if sess is None:
        x=torch.tensor([prefix+qids],device=device)
        y=model(input_ids=x,use_cache=True,logits_to_keep=1)
    for k in range(12):
        if sess is None:
            pred=int(y.logits[0,-1].argmax())
        else:
            x=torch.tensor([qids+generated],device=device)
            r=engine.query(model,sess,x,query_symbols=[sym])
            escalated |= bool(r.spill.should_escalate_to_ol)
            used |= bool(r.used_session_kv_cache)
            pred=int(r.logits[0,-1].argmax())
        if k==0:ttft=sync()-begin
        if pred in tok.all_special_ids:break
        generated.append(pred)
        if sess is None:
            y=model(input_ids=torch.tensor([[pred]],device=device),past_key_values=y.past_key_values,
                    use_cache=True,logits_to_keep=1)
    return dict(answer=tok.decode(generated).strip(),first_ms=round(ttft*1000,2),
                total_ms=round((sync()-begin)*1000,2),escalation_requested=escalated,used_session=used)

def qa(model,tok,size,chunk):
    text,facts=make_case(tok,size)
    ids,offsets,mode=bench._encode_with_offsets(tok,text)
    print('QA',len(ids),mode,flush=True)
    assert all(text.count(code)==1 for _,_,code in facts)
    rows=[];gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    for name,key,code in facts:
        q=f'\n问题：{name}仓库（{key}_PICKUP_CODE）的提货编号是什么？只输出六位数字。<|im_end|>\n<|im_start|>assistant\n'
        full=decode(model,tok,ids,q)
        rows.append(dict(name=name,symbol=key+'_PICKUP_CODE',expected=code,q=q,full=full,full_ok=full['answer']==code))
        print('Full',name,full,flush=True)
    full_peak=torch.cuda.max_memory_allocated()/2**30
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    engine=CLSV2Engine(CLSV2Config(chunk_size=chunk,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(model)))
    sites=SiteTableExtractor().extract(text)
    start=sync()
    reg=engine.prefill(model,torch.tensor([ids],device=device),source_text=text,offset_mapping=offsets,site_table=sites)
    pre=sync()-start
    sess=engine.materialize_session(model,reg,device=device)
    mat=sync()-start-pre
    print('Register',reg.exact_bytes(),reg.meta,sess.query_stats(),flush=True)
    for row in rows:
        compressed=decode(model,tok,None,row['q'],engine,sess,row['symbol'])
        row.update(compressed=compressed,compressed_ok=compressed['answer']==row['expected'],
                   retained=reg.contains_text_span(row['expected'],tokenizer=tok))
        print('CLS',row['name'],compressed,flush=True)
    data=dict(model=modeldir.name,precision='BF16',context_tokens=len(ids),chunk_size=chunk,
              register_bytes=reg.exact_bytes(),session_kv_bytes=sess.session_kv_bytes(),
              prefill_s=pre,materialize_s=mat,full_peak_GiB=full_peak,cls_peak_GiB=torch.cuda.max_memory_allocated()/2**30,
              stats=reg.meta,rows=rows)
    (output/f'qa-{size}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print('QA results',size,'full',sum(r['full_ok'] for r in rows),'cls',sum(r['compressed_ok'] for r in rows),
          'peak GiB',data['cls_peak_GiB'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--chunk',type=int,default=256)
    p.add_argument('--lengths',default='4096,16384')
    p.add_argument('--test',choices=['bench','qa','both'],default='both')
    args=p.parse_args()
    m,t=load()
    if args.test in ('qa','both'):
        for n in map(int,args.lengths.split(',')):qa(m,t,n,args.chunk)
    gc.collect();torch.cuda.empty_cache()
    if args.test in ('bench','both'):sys.exit(bench_run(m,t,args.lengths,args.chunk))
