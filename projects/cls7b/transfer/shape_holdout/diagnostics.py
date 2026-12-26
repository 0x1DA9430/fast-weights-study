from shape_score import home,read,save,stats,shapes
from statistics import mean
from collections import defaultdict
def analyze():
    rows=read('clusters')
    lookup={(int(r['seed']),r['split'],r['mode'],r['group']):r for r in rows}
    seeds=sorted(set(idx[0] for idx in lookup))
    kinds=dict(xxx='BB',xxy='BA',xyx='AB',xyy='AA',xyz='AA')
    details=[];summary=defaultdict(list)
    for s in seeds:
        def emit(split,mode,group,m,v):
            details.append(dict(seed=s,split=split,mode=mode,group=group,metric=m,value=v))
            summary[split,mode,group,m].append(v)
        for part in ['far','old']:
            def val(mode,g,m='both'):return float(lookup[s,part,mode,g][m])
            for mode in ['full','hold','noise','base']:
                pos=[val(mode,g,m) for g in shapes for j,m in enumerate(['acc12','acc13']) if kinds[g][j]=='B']
                neg=[val(mode,g,m) for g in shapes for j,m in enumerate(['acc12','acc13']) if kinds[g][j]=='A']
                assert len(pos)==4 and len(neg)==6
                emit(part,mode,'equal','positive',mean(pos))
                emit(part,mode,'equal','negative',mean(neg))
                emit(part,mode,'equal','single',mean(pos+neg))
                emit(part,mode,'equal','balanced_single',(mean(pos)+mean(neg))/2)
                emit(part,mode,'equal','AA_rate',val(mode,'equal','AA'))
                emit(part,mode,'equal','B_rate',(sum(pos)+600-sum(neg))/10)
            for g in shapes+['equal','conflict']:
                loss=val('full',g)-val('hold',g)
                kept_loss=val('full_kept',g)-val('kept',g)
                emit(part,'delta',g,'loss',loss)
                emit(part,'delta',g,'other_loss',kept_loss)
                emit(part,'delta',g,'excess_loss',loss-kept_loss)
        for g in shapes+['equal','conflict']:
            for mode in ['hold','full','noise']:
                emit('old-far',mode,g,'both',float(lookup[s,'old',mode,g]['both'])-float(lookup[s,'far',mode,g]['both']))
    output=[]
    for (split,mode,g,m),v in summary.items():
        mu,lo,hi=stats(v)
        output.append(dict(split=split,mode=mode,group=g,metric=m,mean=mu,lo=lo,hi=hi))
    save('diagnostics',output);save('diagnostics_paired',details)
if __name__=='__main__':analyze()
