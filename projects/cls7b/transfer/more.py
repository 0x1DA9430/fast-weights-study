from run import *
from torch.nn import functional as F
def supervised(m,t,d,eng,plan,rev,noisy,qs):
    torch.manual_seed(d['seed'])
    ad=eng.neocortex.hypernet_init.initialize(plan,None,device=device)
    assert all(int(torch.count_nonzero(b))==0 for a,b in ad.values())
    params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
    scale=1.0/math.sqrt(plan.rank)
    opt=torch.optim.AdamW(params,lr=0.0006,weight_decay=.01)
    ab=labels(t)
    x=torch.tensor([enc(t,header+a+' =>') for a,b in d['examples']],device=device)
    y=torch.tensor([b^rev^int(noisy and i in d['shuffle']) for i,(a,b) in enumerate(d['examples'])],device=device)
    assert int(y.sum())==24
    rng=random.Random(791+d['seed'])
    losses=[]
    begin=sync()
    with eng.neocortex.apply_adapters(m,ad,scale=scale):
        for ep in range(4):
            indexes=rng.sample(range(len(x)),len(x))
            for j in range(0,len(x),12):
                ix=indexes[j:j+12]
                opt.zero_grad(set_to_none=True)
                outp=m(input_ids=x[ix],use_cache=False,logits_to_keep=1)
                loss=F.cross_entropy(outp.logits[:,-1,ab].float(),y[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.0)
                opt.step()
                losses.append(float(loss.detach()))
                del outp,loss
    assert all(math.isfinite(v) for v in losses)
    with torch.no_grad():
        packed=eng.neocortex._pack_adapters(ad,plan,scale=scale)
        final=packed.unpack(device=device,dtype=torch.bfloat16)
    stats=dict(elapsed=sync()-begin,losses=losses,rank=plan.rank,modules=len(ad))
    return predict(m,eng,final,enc(t,header),qs,ab),stats
def extra(m,t,d):
    path=out/f"extra-{d['task']}-{d['seed']}.json"
    if path.exists():return
    start=sync();ab=labels(t);head=enc(t,header)
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    data=dict(task=d['task'],seed=d['seed'],labels=ab,worlds=[])
    torch.cuda.reset_peak_memory_stats()
    before=predict(m,CLSV2Engine(),{},head,qs,ab)
    for rev in [0,1]:
        txt=support(d,rev)
        pred={};details={}
        for steps,name in [(1,'fw'),(8,'long')]:
            eng,reg,ad,_,info=fit(m,t,txt,steps=steps)
            pred[name]=predict(m,eng,ad,head,qs,ab);details[name]=info
            del ad
        pred['full']=predict(m,eng,{},enc(t,txt),qs,ab)
        for noisy,name in [(False,'supervised'),(True,'shuffled')]:
            pred[name],details[name]=supervised(m,t,d,eng,reg.neocortex.plan,rev,noisy,qs)
        data['worlds'].append(dict(reversed=rev,pred=pred,details=details))
    assert before==predict(m,CLSV2Engine(),{},head,qs,ab)
    data.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.rename(path)
    print(path.name,round(data['elapsed'],2),'sec',round(data['peak'],2),'GiB',flush=True)
if __name__=='__main__':
    m,t=load()
    for d in json.loads((here/'extra-cases.json').read_text()):
        extra(m,t,d)
