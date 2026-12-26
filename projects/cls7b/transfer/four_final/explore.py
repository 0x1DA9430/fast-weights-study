import itertools as it
from collections import Counter
cells=list(it.combinations(range(4),2))
sh=[''.join(s) for s in it.product('abcd',repeat=4) if list(dict.fromkeys(s))==list('abcd'[:len(set(s))])]
P=[tuple(int(s[a]==s[b]) for s in sh) for a,b in cells]
nn=[tuple(map(int,x)) for x in zip(*P)]
def fam(vals):
 f=set()
 for x,y in it.combinations(vals,2):
  for table in it.product([0,1],repeat=4):
   f.add(tuple(table[2*u+v] for u,v in zip(x,y)))
 return f
F=fam(P)
def fits(ix,j,fs=F):return [q for q in fs if all(q[i]==P[j][i] for i in ix)]
def fmt(ii):return ' '.join(sh[i] for i in ii)
def tally(col=1,n=2):
 groups=[[i for i in range(15) if (P[0][i],P[col][i])==g] for g in [(1,1),(1,0),(0,1),(0,0)]]
 sets=[sum(t,()) for t in it.product(*[list(it.combinations(a,n)) for a in groups])]
 fs={a:[fits(a,k) for k in (0,col)] for a in sets}
 rich=[a for a in sets if all(len(f)==1 for f in fs[a])]
 print(len(F),len(sets),len(rich))
 maps=[]
 for a in sets:
  other=[list(set(g)-set(a))[0] for g in groups[1:3]]
  if not all(any(f[i]!=P[j][i] for f in b) for b,j,i in zip(fs[a],[0,col],other[::-1])):continue
  for b in rich:
   if a[:6]!=b[:6]:continue
   z=set(range(15))-set(a+b)
   maps.append((len(z),a,b,z,other,[len(w) for w in fs[a]]))
 print(len(maps))
 for n,a,b,z,other,f in sorted(maps,reverse=True)[:6]:print(fmt(a),'/',fmt(b[6:]),'/',fmt(z),fmt(other),f)
if __name__=='__main__':tally();tally(5)
