from design import *
from run import *
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
dest=home/'data';dest.mkdir(exist_ok=True)
def masks(L):
    idx=torch.arange(L*12,device=device)
    causal=idx[:,None]>=idx[None,:]
    same=(idx[:,None]//L)==(idx[None,:]//L)
    def mask(allow):return torch.zeros_like(allow,dtype=torch.bfloat16).masked_fill_(~allow,-float('inf'))[None,None]
    return [mask(causal),mask(causal&same)]
def trial(m,t,d):
    s=d['seed'];path=dest/f'{s}.json'
    if path.exists():return
    start=sync();torch.cuda.reset_peak_memory_stats()
    cfg=CLSV2Config(lora_targets=bench.resolve_lora_targets(m))
    eng=CLSV2Engine(cfg);n=eng.neocortex
    plan=neo.plan_neocortex_budget(model=m,budget_bytes=cfg.neocortex_budget_bytes,allowed_targets=cfg.lora_targets,max_rank=cfg.max_lora_rank,dtype=cfg.neocortex_dtype)
    assert plan.rank==32 and len(plan.targets)==112
    scale=1/math.sqrt(plan.rank)
    ab=labels(t);head=enc(t,header)
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    baseline=predict(m,eng,{},head,qs,ab)
    rng=random.Random(791+s)
    batches=[]
    for ep in range(4):
        perm=rng.sample(range(48),48)
        batches.extend([perm[i:i+12] for i in range(0,48,12)])
    doc=dict(seed=s,labels=ab,batches=batches,baseline=baseline,worlds=[])
    for rev in (0,1):
        entries=[head+enc(t,x+' =>')+[ab[y^rev]]+enc(t,'\n') for x,y in d['examples']]
        L=len(entries[0]);doc['length']=L
        assert len(enc(t,'\n'))==1 and all(len(x)==L for x in entries)
        X=torch.tensor(entries,device=device);Y=torch.tensor([y^rev for x,y in d['examples']],device=device)
        positions=torch.arange(12,device=device)*L+L-3
        ms=masks(L)
        def logits(x,mask):
            return m(input_ids=x.reshape(1,-1),attention_mask=mask,use_cache=False,logits_to_keep=positions).logits[0][:,ab].float()
        with torch.no_grad():
            x=X[batches[0]];flip=x.clone();flip[:,-2]=torch.tensor(ab,device=device)[1-Y[batches[0]]]
            assert torch.equal(x[:,-2],torch.tensor(ab,device=device)[Y[batches[0]]])
            orig=logits(x,ms[1]);assert torch.equal(orig,logits(flip,ms[1]))
            unblocked=logits(x,ms[0]);changed=logits(flip,ms[0])
            assert torch.equal(unblocked[0],changed[0])
            diff=float((unblocked-changed).abs().max())
            assert diff>0
        prefix=sum([entries[i] for i in batches[0][:11]],[])+head
        pred={};details={};ctx={'base':predict(m,eng,{},prefix,qs[32:],ab)}
        for a in random.Random(121*s+rev).sample(list('ABCD'),4):
            torch.manual_seed(s)
            mask=ms[int(a in 'BD')];accum=8 if a in 'AB' else 1
            ad=n.hypernet_init.initialize(plan,None,device=device)
            params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
            opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
            losses=[];correct=[];clamps=0;grads=[]
            with n.apply_adapters(m,ad,scale=scale):
                for k,ix in enumerate(batches):
                    z=logits(X[ix],mask)
                    loss=F.cross_entropy(z,Y[ix])
                    losses.append(float(loss.detach()));correct.append(int((z.argmax(1)==Y[ix]).sum()))
                    (loss/accum).backward()
                    if (k+1)%accum==0:
                        grads.append(float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)))
                        opt.step();opt.zero_grad(set_to_none=True)
                        clamps+=neo.clamp_adapters_trust_region(ad,scale,.15)[0]
                    del z,loss
            clamps+=neo.clamp_adapters_trust_region(ad,scale,.1455)[0]
            with torch.no_grad():
                norms=[neo.lora_effective_fro_norm(u,v,scale=scale) for u,v in ad.values()]
                packed=n._pack_adapters(ad,plan,scale=scale)
                ready=packed.unpack(device=device,dtype=torch.bfloat16)
            pred[a]=predict(m,eng,ready,head,qs,ab)
            ctx[a]=predict(m,eng,ready,prefix,qs[32:],ab)
            details[a]=dict(loss=losses,correct=correct,clamps=clamps,grads=grads,norm=norms)
            del opt,params,ad,ready,packed
        doc['worlds'].append(dict(pred=pred,details=details,ctx=ctx,mask_probe=diff))
    assert baseline==predict(m,eng,{},head,qs,ab)
    doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
    print(path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    assert data()==json.loads((home/'cases.json').read_text())
    m,t=load()
    for d in data():trial(m,t,d)
