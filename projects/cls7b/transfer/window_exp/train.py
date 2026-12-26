from design import *
from run import *
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
dest=home/'data';dest.mkdir(exist_ok=True)
def attention(L,k):
    i=torch.arange(23*L,device=device)
    r=i//L
    keep=(i[:,None]>=i[None,:]) & ((r[:,None]==r[None,:])|((r[None,:]<11)&(r[None,:]>=11-k)))
    # Transitive closure is contained in the same mask, including at deeper layers.
    row=keep[L-1::L,::L].cpu().int()
    assert torch.all((row@row>0)==row.bool())
    assert (row[11:].sum(1)==k+1).all()
    return torch.zeros_like(keep,dtype=torch.bfloat16).masked_fill_(~keep,-float('inf'))[None,None]
def trial(m,t,d):
    seed=d['seed'];start=sync()
    cfg=CLSV2Config(lora_targets=bench.resolve_lora_targets(m))
    eng=CLSV2Engine(cfg);n=eng.neocortex
    plan=neo.plan_neocortex_budget(model=m,budget_bytes=cfg.neocortex_budget_bytes,allowed_targets=cfg.lora_targets,max_rank=cfg.max_lora_rank,dtype=cfg.neocortex_dtype)
    assert plan.rank==32 and len(plan.targets)==112
    scale=1/math.sqrt(plan.rank)
    ab=labels(t);head=enc(t,header)
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    rng=random.Random(791+seed);batches=[]
    for ep in range(4):
        perm=rng.sample(range(48),48)
        rows=[perm[i:i+12] for i in range(0,48,12)]
        batches.extend([rows[j-1][:11]+rows[j] for j in range(4)])
    assert all(len(set(row))==23 for row in batches)
    base=predict(m,eng,{},head,qs,ab)
    L=20
    index=torch.arange(11,23,device=device)*L+L-3
    pos=torch.cat([torch.arange(11*L,device=device),torch.arange(11*L,12*L,device=device).repeat(12)])[None,:]
    def logits(x,mask):
        return m(input_ids=x.reshape(1,-1),position_ids=pos,attention_mask=mask,use_cache=False,logits_to_keep=index).logits[0][:,ab].float()
    for k in random.Random(831+seed).sample(range(12),12):
        path=dest/f'{seed}-{k:02}.json'
        if path.exists():continue
        start=sync();torch.cuda.reset_peak_memory_stats()
        mask=attention(L,k)
        doc=dict(seed=seed,k=k,labels=ab,batches=batches,baseline=base,worlds=[])
        for rev in (0,1):
            torch.manual_seed(seed)
            entries=[head+enc(t,x+' =>')+[ab[y^rev]]+enc(t,'\n') for x,y in d['examples']]
            assert all(len(x)==L for x in entries)
            X=torch.tensor(entries,device=device);Y=torch.tensor([y^rev for x,y in d['examples']],device=device)
            def prefix(num):return sum([entries[i] for i in batches[0][11:22][11-num:]],[])+head
            with torch.no_grad():
                x=X[batches[0]];flip=x.clone()
                flip[:11-k,-2]=torch.tensor(ab,device=device)[1-Y[batches[0][:11-k]]]
                flip[11:,-2]=torch.tensor(ab,device=device)[1-Y[batches[0][11:]]]
                assert torch.equal(x[:,-2],torch.tensor(ab,device=device)[Y[batches[0]]])
                raw=logits(x,mask)
                assert torch.equal(raw,logits(flip,mask))
                probe=0.
                if k:
                    flip[11-k:11,-2]=torch.tensor(ab,device=device)[1-Y[batches[0][11-k:11]]]
                    probe=float((raw-logits(flip,mask)).abs().max())
                    assert probe>0
                frozen=predict(m,eng,{},prefix(k),qs[32:],ab) if k else base[32:]
            ad=n.hypernet_init.initialize(plan,None,device=device)
            params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
            opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
            losses=[];correct=[];clamps=0;grads=[]
            with n.apply_adapters(m,ad,scale=scale):
                for ix in batches:
                    z=logits(X[ix],mask);y=Y[ix[11:]]
                    loss=F.cross_entropy(z,y)
                    losses.append(float(loss.detach()));correct.append(int((z.argmax(1)==y).sum()))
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
            pred=predict(m,eng,ready,head,qs,ab)
            full=predict(m,eng,ready,prefix(11),qs[32:],ab)
            matched=pred[32:] if not k else full if k==11 else predict(m,eng,ready,prefix(k),qs[32:],ab)
            doc['worlds'].append(dict(pred=pred,full=full,matched=matched,frozen=frozen,probe=probe,loss=losses,correct=correct,clamps=clamps,grads=grads,norm=norms))
            del opt,params,ad,ready,packed
        assert base==predict(m,eng,{},head,qs,ab)
        doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
        print(path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    assert data()==json.loads((home/'cases.json').read_text())
    m,t=load()
    for d in data():trial(m,t,d)
