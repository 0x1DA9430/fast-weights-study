from design import *
from run import load, sync, enc, labels, header, device, bench, CLSV2Config, CLSV2Engine, torch, pack
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
import math
dest=home/'data';dest.mkdir(exist_ok=True)
def trial(m,t,d):
    s=d['seed']
    path=dest/f'{s}.json'
    if path.exists():return
    start=sync();torch.cuda.reset_peak_memory_stats()
    cfg=CLSV2Config(lora_targets=bench.resolve_lora_targets(m))
    eng=CLSV2Engine(cfg);n=eng.neocortex
    n.hypernet_init.seed=s
    plan=neo.plan_neocortex_budget(model=m,budget_bytes=cfg.neocortex_budget_bytes,allowed_targets=cfg.lora_targets,max_rank=cfg.max_lora_rank,dtype=cfg.neocortex_dtype)
    assert plan.rank==32 and len(plan.targets)==112
    scale=1/math.sqrt(plan.rank)
    ab=labels(t)
    def inputs(questions):
        seq=[enc(t,header+x+' =>') for x in questions]
        assert all(len(a)==18 and a==enc(t,header)+enc(t,x+' =>') for x,a in zip(questions,seq))
        return torch.tensor(seq,device=device)
    full_inputs=inputs(d['examples'])
    query=inputs([q for split in d['tests'].values() for q in split])
    assert len(query)==280 and len(set(map(tuple,query.tolist())))==280
    ix=torch.tensor(d['batches'],device=device)
    def logits(rows):
        o=m(input_ids=rows,use_cache=False,logits_to_keep=1)
        assert o.past_key_values is None
        return o.logits[:,-1]
    @torch.no_grad()
    def measure(ad):
        out=[]
        with n.apply_adapters(m,ad,scale=1.0):
            for part in query.split(48):out.extend(pack(logits(part),ab))
        return out
    base=measure({})
    doc=dict(seed=s,targets=ab,header=header,baseline=base,fits={},query_ids=query.tolist(),train_ids=full_inputs.tolist())
    for name in d['order']:
        t0=sync();torch.manual_seed(s)
        rows,labels0=make(d,name)
        x=inputs(rows)
        y=torch.tensor(labels0,device=device)
        assert torch.equal(x,full_inputs[d['indices'][name.split('_')[1]][int(name[2])-2]])
        assert x.shape==(48,18) and y.sum().item()==24
        ad=n.hypernet_init.initialize(plan,None,device=device)
        params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
        opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
        losses=[];correct=[];grads=[];clamps=0
        with n.apply_adapters(m,ad,scale=scale):
            for j,idx in enumerate(ix):
                z=logits(x[idx])[:,ab].float()
                if j==0:
                    if 'initial' not in doc:doc['initial']={}
                    first=doc['initial']
                    for row,ab0 in zip(idx.tolist(),z.detach().tolist()):
                        q=rows[row]
                        if q in first:assert first[q]==ab0
                        first[q]=ab0
                loss=F.cross_entropy(z,y[idx])
                losses.append(float(loss.detach()));correct.append(int((z.argmax(1)==y[idx]).sum()))
                loss.backward()
                grads.append(float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)))
                opt.step();opt.zero_grad(set_to_none=True)
                clamps+=neo.clamp_adapters_trust_region(ad,scale,.15)[0]
                del z,loss
        clamps+=neo.clamp_adapters_trust_region(ad,scale,.1455)[0]
        with torch.no_grad():
            norms=[neo.lora_effective_fro_norm(u,v,scale=scale) for u,v in ad.values()]
            packed=n._pack_adapters(ad,plan,scale=scale)
            ready=packed.unpack(device=device,dtype=torch.bfloat16)
        pred=measure(ready)
        del opt,params,ad,ready,packed
        with torch.no_grad():
            assert pack(logits(query[:48]),ab)==base[:48]
        doc['fits'][name]=dict(pred=pred,loss=losses,correct=correct,clamps=clamps,grads=grads,norm=norms,seconds=sync()-t0)
        print(s,name,round(doc['fits'][name]['seconds'],2),flush=True)
    assert base==measure({})
    doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
    print('verified',path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    check()
    m,t=load()
    for case in data():trial(m,t,case)
