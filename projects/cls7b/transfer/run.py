import sys,os,time,json,dataclasses,random,hashlib,math
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from run7b import load,sync,device,bench,CLSV2Config,CLSV2Engine,torch,SiteTableExtractor
from dataset import *
out=Path.home()/'ai/outputs/cls-transfer'
out.mkdir(parents=True,exist_ok=True)
def enc(t,s):return t.encode(s,add_special_tokens=False)
def labels(t):
    ab=[enc(t,' '+c) for c in 'AB']
    assert all(len(x)==1 for x in ab)
    return [x[0] for x in ab]
def pack(logits,ab):
    scores=logits[:,ab].float()
    tops=logits.argmax(-1)
    return [[float(a),float(b),int(c)] for (a,b),c in zip(scores.cpu().tolist(),tops.cpu().tolist())]
@torch.no_grad()
def predict(m,eng,ad,header_ids,queries,ab,cache=None):
    ans=[]
    with eng.neocortex.apply_adapters(m,ad,scale=1.0):
        if cache is None and len(header_ids)>32:
            cache=m(input_ids=torch.tensor([header_ids],device=device),use_cache=True,logits_to_keep=1).past_key_values
            header_ids=[]
        batch=24 if cache is not None else 24
        import copy
        for i in range(0,len(queries),batch):
            q=queries[i:i+batch]
            past=None
            if cache is not None:
                past=copy.deepcopy(cache)
                past.batch_repeat_interleave(len(q))
            x=torch.tensor([header_ids+v for v in q],device=device)
            y=m(input_ids=x,past_key_values=past,use_cache=past is not None,logits_to_keep=1)
            ans+=pack(y.logits[:,-1],ab)
            del y,past
    return ans
def fit(m,t,txt,steps=1,need_init=False):
    ids,off,_=bench._encode_with_offsets(t,txt)
    cfg=CLSV2Config(chunk_size=256,chunk_overlap=32,lora_targets=bench.resolve_lora_targets(m),ttt_steps=steps)
    eng=CLSV2Engine(cfg);x=torch.tensor([ids],device=device)
    calls={};orig=eng.neocortex.prefill
    def hooked(*a,**kw):
        if need_init:
            initial=CLSV2Engine(dataclasses.replace(cfg,ttt_steps=0))
            pack0,_=initial.neocortex.prefill(*a,**kw)
            calls['zero']=pack0.unpack(device=device,dtype=torch.bfloat16)
        start=sync()
        packed,stats=orig(*a,**kw)
        calls['sec']=sync()-start;calls['stats']=stats
        return packed,stats
    eng.neocortex.prefill=hooked
    reg=eng.prefill(m,x,source_text=txt,offset_mapping=off,site_table=SiteTableExtractor().extract(txt))
    eng.neocortex.prefill=orig
    ad=reg.neocortex.unpack(device=device,dtype=torch.bfloat16)
    info=dict(tokens=len(ids),kept=reg.hippocampus_token_ids().tolist()==ids,kept_len=len(reg.hippocampus_token_ids()),
        shed=reg.meta['noise_shed_ratio'],stats=calls['stats'],adapt_s=calls['sec'],flag=reg.spill_summary().should_escalate_to_ol)
    return eng,reg,ad,calls.get('zero'),info
def trial(m,t,d):
    path=out/f"{d['task']}-{d['seed']}.json"
    if path.exists():return
    torch.manual_seed(d['seed'])
    start=sync();ab=labels(t);head=enc(t,header)
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    assert len(set(map(len,qs)))==1 and len(qs)==48
    data=dict(task=d['task'],seed=d['seed'],labels=ab,worlds=[])
    torch.cuda.reset_peak_memory_stats()
    before=predict(m,CLSV2Engine(),{},head,qs,ab)
    for rev in (0,1):
        txt=support(d,rev);ids=enc(t,txt)
        assert ids==head+sum([enc(t,x+' =>')+[ab[y^rev]]+enc(t,'\n') for x,y in d['examples']],[])
        eng,reg,ad,init,info=fit(m,t,txt,need_init=True)
        preds={'base':before,'fw':predict(m,eng,ad,head,qs,ab),'init':predict(m,eng,init,head,qs,ab)}
        preds['full']=predict(m,eng,{},ids,qs,ab)
        preds['retained']=preds['full'] if info['kept'] else predict(m,eng,{},reg.hippocampus_token_ids().tolist(),qs,ab)
        sess=eng.materialize_session(m,reg,device=device)
        kv=sess.hippocampus_kv.materialize_for_query(device=device)
        preds['cls']=predict(m,eng,sess.neocortex_adapters,[],qs,ab,kv)
        check=eng.query(m,sess,torch.tensor([qs[32]],device=device))
        info['reference']=pack(check.logits[:,-1],ab)[0]
        del check,sess,kv,ad,init,reg
        txt2=support(d,rev,True)
        bad,_,badad,_,badinfo=fit(m,t,txt2)
        preds['random']=predict(m,bad,badad,head,qs,ab)
        del bad,badad
        data['worlds'].append(dict(reversed=rev,fit=info,control=badinfo,pred=preds))
    after=predict(m,CLSV2Engine(),{},head,qs,ab)
    data.update(unchanged=after==before,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    assert before==after
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.rename(path)
    print(path.name, round(data['elapsed'],2),'sec',round(data['peak'],2),'GiB',info['tokens'],info['kept'],[int(w['fit']['stats']['ttt_steps_run']) for w in data['worlds']],flush=True)
def cases():
    for line in (here/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h
    return json.loads((here/'cases.json').read_text())
if __name__=='__main__':
    m,t=load()
    for d in cases():trial(m,t,d)
