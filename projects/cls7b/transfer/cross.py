from run import *
import more
from crossdata import variants
def grouped(m,eng,ad,prefix,qs,ab):
    result=[]
    for v in variants:
        assert len(set(map(len,qs[v])))==1
        result+=predict(m,eng,ad,prefix,qs[v],ab)
    return result
# The only change in the supervised path is evaluating the fixed adapter on four query batches.
more.predict=grouped
def run_cross(m,t,d):
    path=out/f"cross-match-{d['seed']}.json"
    if path.exists():return
    start=sync();ab=labels(t);head=enc(t,header)
    qs={k:[enc(t,x+' =>') for x,y in rows] for k,rows in d['tests'].items()}
    data=dict(task=d['task'],seed=d['seed'],labels=ab,worlds=[])
    torch.cuda.reset_peak_memory_stats()
    before=grouped(m,CLSV2Engine(),{},head,qs,ab)
    for rev in [0,1]:
        txt=support(d,rev)
        pred={'base':before};details={}
        eng,reg,ad,_,info=fit(m,t,txt)
        pred['fw']=grouped(m,eng,ad,head,qs,ab);details['fw']=info
        pred['full']=grouped(m,eng,{},enc(t,txt),qs,ab)
        for noisy,name in [(False,'supervised'),(True,'shuffled')]:
            pred[name],details[name]=more.supervised(m,t,d,eng,reg.neocortex.plan,rev,noisy,qs)
        data['worlds'].append(dict(reversed=rev,pred=pred,details=details))
    assert before==grouped(m,CLSV2Engine(),{},head,qs,ab)
    data.update(unchanged=True,elapsed=sync()-start,peak=torch.cuda.max_memory_allocated()/2**30)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.rename(path)
    print(path.name,round(data['elapsed'],2),'sec',round(data['peak'],2),'GiB',flush=True)
if __name__=='__main__':
    for line in (here/'cross.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h
    m,t=load()
    for d in json.loads((here/'cross-cases.json').read_text()):run_cross(m,t,d)
