import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent.parent))
from prompts import build,make
from design import *
from run import *
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
dest=home/'source_final'/'data';dest.mkdir(exist_ok=True)
@torch.no_grad()
def predict(m,eng,ad,header_ids,queries,ab,cache=None):
    ans=[]
    with eng.neocortex.apply_adapters(m,ad,scale=1.0):
        if cache is None and len(header_ids)>0:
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
    qs=[enc(t,x+' =>') for x,y in d['tests']['far']]
    assert len(qs)==16
    batches=d['batches']
    qm=enc(t,' ?');us=enc(t,' _')
    assert len(qm)==len(us)==1
    masked=[head+enc(t,x+' =>')+qm+enc(t,'\n') for x,y in d['examples']]
    assert all(len(x)==20 for x in masked)
    prefixes=build(d,lambda x:enc(t,x),head,qm)
    prior=json.loads((home/'data'/f'{seed}-02.json').read_text())
    for b in '01':assert prefixes['B'+b]==prior['prefixes']['2_'+b]
    def measure(ready):
        return {key:predict(m,eng,ready,prefix,qs,ab) for key,prefix in prefixes.items()}
    base={'A':predict(m,eng,{},head,qs,ab)}
    L=20
    index=torch.arange(11,23,device=device)*L+L-3
    pos=torch.cat([torch.arange(11*L,device=device),torch.arange(11*L,12*L,device=device).repeat(12)])[None,:]
    def logits(x,mask):
        return m(input_ids=x.reshape(1,-1),position_ids=pos,attention_mask=mask,use_cache=False,logits_to_keep=index).logits[0][:,ab].float()
    for k in [2]:
        path=dest/f'{seed}-{k:02}.json'
        if path.exists():continue
        start=sync();torch.cuda.reset_peak_memory_stats()
        mask=attention(L,k)
        doc=dict(rows=make(d),seed=seed,k=k,labels=ab,marks=qm+us,prefixes=prefixes,baseline=base,worlds=[])
        for rev in (0,1):
            torch.manual_seed(seed)
            entries=[head+enc(t,x+' =>')+[ab[y^rev]]+enc(t,'\n') for x,y in d['examples']]
            assert all(len(x)==L for x in entries)
            X=torch.tensor([[masked[i] if p<11 else entries[i] for p,i in enumerate(ix)] for ix in batches],device=device)
            Y=torch.tensor([[d['examples'][i][1]^rev for i in ix[11:]] for ix in batches],device=device)
            assert X.shape==(16,23,L) and (X[:,:11,-2]==qm[0]).all()
            assert torch.equal(X[:,11:,-2],torch.tensor(ab,device=device)[Y])
            with torch.no_grad():
                x=X[0];flip=x.clone()
                flip[:11-k,-2]=ab[0]
                flip[11:,-2]=torch.tensor(ab,device=device)[1-Y[0]]
                raw=logits(x,mask)
                assert torch.equal(raw,logits(flip,mask))
                probe=0.
                if k:
                    flip[11-k:11,-2]=ab[0]
                    probe=float((raw-logits(flip,mask)).abs().max())
                    assert probe>0
            ad=n.hypernet_init.initialize(plan,None,device=device)
            params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
            opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
            losses=[];correct=[];clamps=0;grads=[]
            with n.apply_adapters(m,ad,scale=scale):
                for step in range(16):
                    z=logits(X[step],mask);y=Y[step]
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
            pred=measure(ready)
            doc['worlds'].append(dict(pred=pred,probe=probe,loss=losses,correct=correct,clamps=clamps,grads=grads,norm=norms))
            del opt,params,ad,ready,packed
        assert base['A']==predict(m,eng,{},head,qs,ab)
        tokens=sorted(set(row[2] for res in [base]+[w['pred'] for w in doc['worlds']] for table in res.values() for row in table))
        doc['tokens']={tok:t.decode([tok]) for tok in tokens}
        doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
        print(path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    check()
    m,t=load()
    for d in data():trial(m,t,d)
