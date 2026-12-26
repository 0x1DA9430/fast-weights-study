from run import *
import hybrid_cls_v2.neocortex as neo
from torch.nn import functional as F
def train(m,t,d,rev,arm,n,ab):
    cfg=n.config
    plan=neo.plan_neocortex_budget(model=m,budget_bytes=cfg.neocortex_budget_bytes,allowed_targets=cfg.lora_targets,max_rank=cfg.max_lora_rank,dtype=cfg.neocortex_dtype)
    ad=n.hypernet_init.initialize(plan,None,device=device)
    params=[p.requires_grad_(True) for pair in ad.values() for p in pair]
    scale=1/math.sqrt(plan.rank)
    opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.01)
    x=torch.tensor([enc(t,header+a+' =>') for a,b in d['examples']],device=device)
    y=torch.tensor([b^rev for a,b in d['examples']],device=device)
    rng=random.Random(791+d['seed']);losses=[];count=0
    with n.apply_adapters(m,ad,scale=scale):
        for epoch in range(4):
            order=rng.sample(range(48),48)
            for i in range(0,48,12):
                ix=order[i:i+12];opt.zero_grad(set_to_none=True)
                logits=m(input_ids=x[ix],use_cache=False).logits
                if arm in 'CD':
                    loss=F.cross_entropy(logits[:,-1,ab].float(),y[ix])
                else:
                    targets=torch.cat([x[ix,1:],torch.tensor(ab,device=device)[y[ix],None]],1)
                    loss=F.cross_entropy(logits.flatten(0,1).float(),targets.flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                if arm in 'AC':count+=neo.clamp_adapters_trust_region(ad,scale,.15)[0]
                losses.append(float(loss.detach()));del logits,loss
    if arm in 'AC':count+=neo.clamp_adapters_trust_region(ad,scale,.1455)[0]
    norms=[neo.lora_effective_fro_norm(a,b,scale=scale) for a,b in ad.values()]
    with torch.no_grad():packed=n._pack_adapters(ad,plan,scale=scale)
    return packed,dict(norm=norms,loss=losses,clamps=count,lr=[.0006]*16)
