"""Post hoc diagnostics. Run with Python 3 inside this archive. No dependencies."""
from pathlib import Path
import csv, io, zipfile
from collections import defaultdict
from statistics import mean
root=Path(__file__).resolve().parent
groups=defaultdict(dict)
with (root.parent/'projects/cls7b/transfer/matrix_exp/trials.csv').open(encoding='utf-8-sig',newline='') as file:
  for r in csv.DictReader(file):
   if r['train']=='base':continue
   key=int(r['seed']),int(r['train']),r['test'],int(r['bank'])
   groups[key][int(r['rev']),int(r['question'])]=r
stats={}
for key,g in groups.items():
 assert len(g)==32
 ab,exact,strict,auc,sets=[],[],[],[],[]
 for rev in (0,1):
  rows=[g[rev,i] for i in range(16)]
  v=[float(r['logit_B'])-float(r['logit_A']) for r in rows]
  y=[r['truth']=='B' for r in rows]
  assert sum(y)==8
  def hits(field):return {i for i,r in enumerate(rows) if int(r[field])}
  ab.append(hits('ab_ok'))
  exact.append(hits('exact_ok'))
  strict.append({i for i in ab[-1] if v[i]!=0})
  auc.append(mean((a>b)+.5*(a==b) for a,t in zip(v,y) if t for b,u in zip(v,y) if not u))
  # Label-aware upper bound, never an out-of-sample accuracy estimate.
  sets.append([{i for i in range(16) if (v[i]>cut)==y[i]} for cut in [-float('inf')]+v])
 assert all(g[0,i]['truth']!=g[1,i]['truth'] and g[0,i]['triple']==g[1,i]['triple'] for i in range(16))
 stats[key]=dict(single_AB=sum(map(len,ab))/32,paired_AB=len(set.intersection(*ab))/16,
  paired_no_ties=len(set.intersection(*strict))/16,single_top=sum(map(len,exact))/32,
  paired_top=len(set.intersection(*exact))/16,auc=mean(auc),
  oracle_paired=max(len(a&b) for a in sets[0] for b in sets[1])/16)
out=[]
for k in ['positive',0,1,2,3,6,11]:
 for j in ['0','1','2','3','6','11','blank','text']:
  for s in ['all']+list(range(9201,9211)):
   rows=[v for (seed,h,l,b),v in stats.items() if (s=='all' or s==seed) and (h>0 if k=='positive' else h==k) and j==l]
   entry=dict(train=k,test=j,seed=s,**{m:round(mean(r[m] for r in rows)*100,6) for m in rows[0]})
   if s=='all' and k=='positive' and j in ('0','2'): print(entry)
   out.append(entry)
with (root/'fw-review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]))
 w.writeheader()
 w.writerows(out)
