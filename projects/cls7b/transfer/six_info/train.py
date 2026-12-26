from design import *
from run import *
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
dest=home/'data';dest.mkdir(exist_ok=True)
def attention(L,isolated):
    i=torch.arange(18*L,device=device)
    r=i//L
    keep=(i[:,None]>=i[None,:]) & ((r[:,None]==r[None,:])|((r[None,:]<6)&(not isolated)))
    row=keep[L-1::L,::L].cpu().int()
    assert torch.all((row@row>0)==row.bool())
    assert (row[6:].sum(1)==(1 if isolated else 7)).all()
    return torch.zeros_like(keep,dtype=torch.bfloat16).masked_fill_(~keep,-float('inf'))[None,None]
def trial(m,t,d):
    seed=d['seed']
    cfg=CLSV2Config(lora_targets=bench.resolve_lora_targets(m))
    eng=CLSV2Engine(cfg);n=eng.neocortex
    plan=neo.plan_neocortex_budget(model=m,budget_bytes=cfg.neocortex_budget_bytes,allowed_targets=cfg.lora_targets,max_rank=cfg.max_lora_rank,dtype=cfg.neocortex_dtype)
    assert plan.rank==32 and len(plan.targets)==112
    scale=1/math.sqrt(plan.rank)
    ab=labels(t);head=enc(t,header);qmark=enc(t,' ?')
    assert len(qmark)==1 and qmark[0] not in ab
    vocab=ab+qmark
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    base=predict(m,eng,{},head,qs,ab)
    L=20
    index=torch.arange(6,18,device=device)*L+L-3
    pos=torch.cat([torch.arange(6*L,device=device),torch.arange(6*L,7*L,device=device).repeat(12)])[None,:]
    def logits(x,mask):
        return m(input_ids=x.reshape(1,-1),position_ids=pos,attention_mask=mask,use_cache=False,logits_to_keep=index).logits[0][:,ab].float()
    def entry(i,label):
        return head+enc(t,d['examples'][i][0]+' =>')+[vocab[label]]+enc(t,'\n')
    def prefix(a,rev):
        return sum([entry(i,v) for i,v in zip(d['query_support'],support_labels(d,16,a,rev))],[])+head
    for a in d['order']:
        path=dest/f'{seed}-{a}.json'
        if path.exists():continue
        start=sync();torch.cuda.reset_peak_memory_stats()
        mask=attention(L,a=='F')
        doc=dict(seed=seed,arm=a,labels=vocab,baseline=base,worlds=[])
        for rev in (0,1):
            torch.manual_seed(seed)
            X=[];Y=[];shown=[]
            for j,ix in enumerate(d['batches']):
                ss=support_labels(d,j,a,rev);shown.append(ss)
                y=[d['examples'][i][1]^rev for i in ix[6:]]
                X.append([entry(i,v) for i,v in zip(ix,ss+y)])
                Y.append(y)
            X=torch.tensor(X,device=device);Y=torch.tensor(Y,device=device)
            assert X.shape==(16,18,L) and torch.equal(X[:,6:,-2],torch.tensor(ab,device=device)[Y])
            assert torch.equal(X[:,:6,-2],torch.tensor(vocab,device=device)[torch.tensor(shown,device=device)])
            with torch.no_grad():
                x=X[0];flip=x.clone()
                flip[6:,-2]=torch.tensor(ab,device=device)[1-Y[0]]
                raw=logits(x,mask)
                assert torch.equal(raw,logits(flip,mask))
                flip[:6,-2]=torch.where(x[:6,-2]==ab[0],ab[1],ab[0])
                probe=float((raw-logits(flip,mask)).abs().max())
                assert (probe>0)==(a!='F')
                frozen=predict(m,eng,{},prefix(a,rev),qs[32:],ab) if a!='F' else base[32:]
            ad=n.hypernet_init.initialize(plan,None,device=device)
            params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
            opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
            losses=[];correct=[];clamps=0;grads=[]
            with n.apply_adapters(m,ad,scale=scale):
                for j in range(16):
                    z=logits(X[j],mask);y=Y[j]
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
            good=predict(m,eng,ready,prefix('A',rev),qs[32:],ab)
            bad=predict(m,eng,ready,prefix('A',1-rev),qs[32:],ab)
            matched=pred[32:] if a=='F' else good if a=='A' else predict(m,eng,ready,prefix(a,rev),qs[32:],ab)
            doc['worlds'].append(dict(pred=pred,good=good,bad=bad,matched=matched,frozen=frozen,shown=shown,probe=probe,loss=losses,correct=correct,clamps=clamps,grads=grads,norm=norms))
            del opt,params,ad,ready,packed
        assert base==predict(m,eng,{},head,qs,ab)
        doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
        tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
        print(path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h
    assert data()==json.loads((home/'cases.json').read_text())
    m,t=load()
    for d in data():trial(m,t,d)
