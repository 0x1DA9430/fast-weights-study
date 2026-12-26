"""Offline cross-checks using direct scoring, brute force segment fits and masks."""
from analysis import *
def verify_masks():
    # Rows are 0..10 candidates, 11..22 targets. Test transitive ancestry.
    for k in range(12):
        i=np.arange(460);r=i//20
        mask=(i[:,None]>=i[None,:]) & ((r[:,None]==r[None,:])|((r[None,:]<11)&(r[None,:]>=11-k)))
        ancestors=[]
        for p in range(460):
            direct=set(np.where(mask[p])[0])
            for j in list(direct):
                if j<p:direct.update(ancestors[j])
            ancestors.append(direct)
        for j in range(11,23):
            p=20*j+17
            expected=set(range((11-k)*20,220))|set(range(j*20,p+1))
            assert ancestors[p]==expected
            assert p+1 not in expected
def brute(y):
    x=y.mean(0)
    def se(j):
        return sum(((a-a.mean())**2).sum() for a in [x[:j],x[j:]])
    a=np.array([se(j) for j in range(1,12)])
    return int(np.flatnonzero(a<=a.min()+1e-8)[0])+1
def fixtures():
    verify_masks()
    for curve,flag in [(np.full(12,53.),False),(99.-np.arange(12)*3,False),(100.-.22*np.arange(12)**2,False),(np.log1p(np.arange(12))*(-9)+99.,False)]:
        v=np.tile(curve,(8,1))
        assert compare(v)[0]['passed']==flag
    for j in range(1,12):
        v=np.tile(np.where(np.arange(12)<j,97.,65.),(8,1))
        rs=compare(v)[0]
        assert rs['passed'] and rs['cut']==j and rs['max_residual_at']==j
    print('All 144 target mask checks, smooth curves and 11 synthetic jumps passed')
def audit():
    check()
    scores=list(csv.DictReader((home/'scores.csv').open(encoding='utf-8-sig')))
    assert len(scores)==72
    for g in ('far','matched','full','frozen'):
        y=[]
        for d in data():
            s=d['seed'];row=[]
            first=None
            for k in range(12):
                z=json.loads((dest/f'{s}-{k:02}.json').read_text())
                if first is None:first=z
                assert z['batches']==first['batches'] and z['baseline']==first['baseline']
                n=0
                for rev,w in enumerate(z['worlds']):
                    vals=w['pred'][-16:] if g=='far' else w[g]
                    for (item,target),(a,b,_) in zip(d['tests']['far'],vals):
                        actual=int(item[0]==item[-1])
                        assert target==actual
                        n+=int(int(np.argmax([a,b]))==(actual if rev==0 else 1-actual))
                row.append(100*n/32)
            y.append(row)
        y=np.asarray(y)
        assert np.allclose(y.mean(0),[float(r['accuracy']) for r in scores if r['split']==g],rtol=0,atol=1e-8)
        if g=='far':
            result=json.loads((home/'summary.json').read_text())
            assert brute(y)==result['cut']
            cv=list(csv.DictReader((home/'cv.csv').open(encoding='utf-8-sig')))
            for j in range(8):
                tr=np.delete(y,j,axis=0)
                cut=brute(tr)
                assert cut==int(cv[j]['cut'])
                pred=np.where(np.arange(12)<cut,tr[:,:cut].mean(),tr[:,cut:].mean())
                assert np.isclose(((pred-y[j])**2).mean(),float(cv[j]['step']))
            # Independently obtain the projected residual jumps by polynomial regression.
            x=np.arange(12)
            res=np.stack([v-np.polyval(np.polyfit(x,v,2),x) for v in y])
            def stat(a):return np.max(np.abs(np.diff(a.mean(0))))
            hits=sum(stat(res*np.array(s)[:,None])>=stat(res)-1e-9 for s in itertools.product([-1,1],repeat=8))
            assert abs(hits/256-result['p_scan'])<1e-9
    print('Verified 48 held-out average scores, seed pairing, folds, cut and scan p')
if __name__=='__main__':
    fixtures()
    if '--fixtures' not in sys.argv:audit()
