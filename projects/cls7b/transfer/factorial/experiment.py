from design import *
from run import *
import hybrid_cls_v2.neocortex as neo
import inspect,textwrap
from torch.nn import functional as F
dest=home/'data';dest.mkdir(exist_ok=True)
def adapted():
    source=textwrap.dedent(inspect.getsource(neo.NeocortexFastWeights.prefill))
    def replace(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b)
    replace('if self.config.fp32_router_guard:', '''if self.arm in "BD": self.config.ttt_trust_region_max_norm=0.
    if self.config.fp32_router_guard:''')
    replace('loss.backward()', '''sel=((targets==self.ab[0])|(targets==self.ab[1])) & (chunk[0,:-1]==self.arrow)
                        self.count+=int(sel.sum())
                        if self.arm in "CD":
                            loss=F.cross_entropy(logits[0,:-1,:][sel][:,self.ab].float(),(targets[sel]==self.ab[1]).long())
                        if self.arm=="A":self.schedule.append(step_lr)
                        else:opt.param_groups[0]["lr"]=self.schedule[steps_run]
                        self.trace.append(float(loss.detach()))
                        loss.backward()''')
    replace('packed = self._pack_adapters(adapters, plan, scale=scale, is_zero=False)','''self.norms=[lora_effective_fro_norm(a,b,scale=scale) for a,b in adapters.values()]
    packed = self._pack_adapters(adapters, plan, scale=scale, is_zero=False)''')
    env=dict(vars(neo));exec(source,env);return env['prefill']
change=adapted()
def execute(m,t,d,mode):
    path=dest/f"{mode}-{d['task']}-{d['seed']}.json"
    if path.exists():return
    start=sync();ab=labels(t);head=enc(t,header)
    qs=[enc(t,x+' =>') for rows in d['tests'].values() for x,y in rows]
    before=predict(m,CLSV2Engine(),{},head,qs,ab)
    torch.cuda.reset_peak_memory_stats()
    doc=dict(task=d['task'],seed=d['seed'],labels=ab,worlds=[])
    for rev in [0,1]:
        txt=support(d,rev);ids,off,_=bench._encode_with_offsets(t,txt)
        engine=CLSV2Engine(CLSV2Config(chunk_size=256,lora_targets=bench.resolve_lora_targets(m)))
        x=torch.tensor([ids],device=device)
        profile=engine.router.route(model=m,token_ids=x,source_text=txt,site_table=SiteTableExtractor().extract(txt),collect_hidden_summary=True,offset_mapping=off)
        kw=dict(model=m,token_ids=x,neo_gate=profile.neo_gate,hidden_summary=profile.chunk_hidden_summary)
        sched=[];pred={};details={}
        for arm in 'ABCD':
            torch.manual_seed(d['seed'])
            e=CLSV2Engine(dataclasses.replace(engine.config));n=e.neocortex
            if mode=='original':
                n.arrow=enc(t,' =>')[-1]
                assert sum(ids[i-1]==n.arrow and v in ab for i,v in enumerate(ids))==48
                n.arm=arm;n.schedule=sched;n.ab=ab;n.count=0;n.trace=[]
                if arm=='A':
                    # Call stock implementation directly. Observe AdamW step LR and pre-pack norms.
                    old=torch.optim.AdamW.step;pack0=n._pack_adapters
                    def capture(opt,*args,**kwargs):
                        sched.append(opt.param_groups[0]['lr'])
                        return old(opt,*args,**kwargs)
                    def observe(adapters,plan,scale,is_zero=False):
                        n.norms=[neo.lora_effective_fro_norm(a,b,scale=scale) for a,b in adapters.values()]
                        return pack0(adapters,plan,scale,is_zero=is_zero)
                    n._pack_adapters=observe;torch.optim.AdamW.step=capture
                    try:packed,stats=n.prefill(**kw)
                    finally:torch.optim.AdamW.step=old
                    n.trace=[None,None]
                else:
                    packed,stats=change(n,**kw)
                    assert n.count==48,(n.count,stats)
                assert stats['ttt_steps_run']==2 and len(sched)==2
                details[arm]=dict(norm=n.norms,loss=n.trace,clamps=stats['ttt_trust_region_clamps'],lr=sched)
            else:
                from independent import train
                packed,details[arm]=train(m,t,d,rev,arm,n,ab)
            assert packed.plan.rank==32 and len(packed.plan.targets)==112
            assert all(math.isfinite(v) for v in details[arm]['loss'] if v is not None)
            pred[arm]=predict(m,e,packed.unpack(device=device,dtype=torch.bfloat16),head,qs,ab)
        doc['worlds'].append(dict(pred=pred,details=details))
    assert before==predict(m,CLSV2Engine(),{},head,qs,ab)
    doc.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(doc,allow_nan=False));tmp.rename(path)
    print(path.name,round(doc['elapsed'],2),round(doc['peak'],2),flush=True)
if __name__=='__main__':
    mode=sys.argv[1];assert mode in ['original','independent']
    assert data()==json.loads((home/'cases.json').read_text())
    m,t=load()
    for d in data():
        if mode=='original' or d['task']=='match':execute(m,t,d,mode)
