"""Secondary contrasts selected after inspecting the first 3 of 8 complete curves."""
from analysis import *
def explore(mat,write=True):
    y=mat('far')
    n=len(y)
    x=np.arange(1.,12.);x=x-x.mean()
    design=np.column_stack([np.ones_like(x),x])
    L=design@np.linalg.pinv(design)
    # Jump at 0–1 plus separate linear tail. This was not a predeclared main model.
    cv=[]
    for j in range(n):
        v=np.delete(y,j,0).mean(0)
        pred=np.r_[v[0],L@v[1:]]
        cv.append(dict(seed=data()[j]['seed'],mse=((y[j]-pred)**2).mean()))
    def slope(v):return v[:,1:]@x/(x@x)
    def centered(v):return v[:,1:3].mean(1)-v[:,9:12].mean(1)
    ua=mat('far','trueA');ub=mat('far','trueB')
    rows=[]
    def add(name,v):
        avg,lo,hi=stats(v)
        rows.append(dict(name=name,estimate=avg,lo=lo,hi=hi,positive=int((v>0).sum()),negative=int((v<0).sum())))
    for key,m in [('far',y),('trueA',ua),('trueB',ub),('frozen',mat('frozen')),('matched',mat('matched')),('full',mat('full')),('auc',mat('far','auc')),('exact',mat('far','exact'))]:
        add(key+'.0-1',m[:,0]-m[:,1])
        add(key+'.0-11',m[:,0]-m[:,11])
        add(key+'.tail_slope',slope(m))
        add(key+'.1_2-9_11',centered(m))
    add('gap change k1 vs 0',(ua-ub)[:,1]-(ua-ub)[:,0])
    add('matched minus frozen at 1',mat('matched')[:,1]-mat('frozen')[:,1])
    add('matched minus far at 1',mat('matched')[:,1]-y[:,1])
    if write:
        save('exploratory',rows);save('exploratory_cv',cv)
    return {r['name']:r for r in rows},float(np.mean([r['mse'] for r in cv]))
if __name__=='__main__':
    scores,z,steps,cv,mat,docs=run('--final' in sys.argv)
    if z['n']>1:print(explore(mat)[1])
