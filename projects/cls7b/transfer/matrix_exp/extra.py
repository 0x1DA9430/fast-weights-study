"""Holdout checks after exploration on the first two seeds. Does not touch training data."""
from analysis import *
from verify import exact,table,close
def selected(vals,m,group):
    def at(k,j,field=m):return np.array([float(vals[s,str(k),str(j)][field]) for s in group])
    def mean(pairs,field=m):return np.mean([at(k,j,field) for k,j in pairs],axis=0)
    def avg(ks,j,field=m):return mean([(k,j) for k in ks],field)
    def match(ks):return mean([(k,k) for k in ks])
    def other(ks):return mean([(k,j) for k in ks for j in ks if k!=j])
    a=P[1:]; b=P[2:]
    tests=dict(two_vs_one=(avg(a,2),avg(a,1)),match_vs_two=(match(b),avg(b,2)),
       interior=(match(a),other(a)),blank_vs_text=(avg(P,'blank'),avg(P,'text')),
       qm_vs_blank=(avg(P,6),avg(P,'blank')),exact_11_vs_1=(avg(P,11,'exact'),avg(P,1,'exact')))
    for k in P:
        keep=[j for j in P if j!=k]
        tests[f'exclude_{k}']=(match(keep),other(keep))
    return tests
def supplement(strict):
    h,file=(home/'supplement.sha256').read_text().split()
    assert hashlib.sha256((home/file).read_bytes()).hexdigest()==h
    vals={(int(r['seed']),r['train'],r['test']):r for r in table('clusters')}
    seeds=sorted({k[0] for k in vals})
    if strict:assert seeds==list(range(9201,9211))
    results=[];rows=[]
    for lab,group in [('all',seeds),('initial',seeds[:2]),('held_out',seeds[2:])]:
        if not group: continue
        statsrows=[]
        for i,(key,(a,b)) in enumerate(selected(vals,'ab',group).items()):
            arr=a-b
            value,lo,hi=stats(arr)
            nums=arr*64*60/100
            assert np.max(abs(nums-np.rint(nums)))<1e-6
            p=''
            if lab=='held_out' and i<6 and len(group)==8:
                p=exact([int(round(v)) for v in nums])
                signs=np.array(list(itertools.product([-1,1],repeat=len(arr))))
                close(p,np.mean(abs(signs@arr)>=abs(arr.sum())-1e-8))
            statsrows.append(dict(subset=lab,contrast=key,n=len(group),left=a.mean(),right=b.mean(),diff=value,
                lo=lo,hi=hi,win=sum(arr>1e-9),tie=sum(abs(arr)<1e-9),lose=sum(arr< -1e-9),raw_p=p,holm_p=''))
            for seed,x,y in zip(group,a,b):rows.append(dict(subset=lab,contrast=key,seed=seed,left=x,right=y,diff=x-y))
        if lab=='held_out' and len(group)==8:
            prev=0
            for i,r in enumerate(sorted(statsrows[:6],key=lambda r:r['raw_p'])):
                prev=max(prev,min(1,r['raw_p']*(6-i)));r['holm_p']=prev
        results+=statsrows
    save('extra',results);save('extra_paired',rows)
    means=[]
    for train in [[0],P,P[1:]]:
        for j in conditions:
            u=dict(train_min=train[0],test=j,n=len(seeds))
            for m in ['ab','exact','valid','question','blank','both','auc','abs_bias','margin']:
                arr=[np.mean([float(vals[s,str(k),j][m]) for k in train]) for s in seeds]
                u[m],u[m+'_lo'],u[m+'_hi']=stats(arr)
            means.append(u)
    save('columns',means)
    if strict:assert len(results)==33
    return results
if __name__=='__main__':
    for r in supplement('--final' in sys.argv):
        if r['subset']=='held_out' and r['holm_p']!='':print(r['contrast'],r['diff'],r['holm_p'])
