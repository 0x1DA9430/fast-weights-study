from pathlib import Path
import sys,json,hashlib,random
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
from dataset import generate
arms='ABCDEF'
def one(s):
    d=generate('match',s)
    rng=random.Random(791+s);batches=[]
    for ep in range(4):
        perm=rng.sample(range(48),48)
        rows=[perm[i:i+12] for i in range(0,48,12)]
        batches.extend([rows[j-1][5:11]+rows[j] for j in range(4)])
    assert all(len(ix)==len(set(ix))==18 for ix in batches)
    rng=random.Random(89321+s)
    d['batches']=batches
    d['revealed']=sum([rng.sample(range(6),6) for _ in range(3)],[])[:17]
    d['noise']=[[rng.randrange(2) for _ in range(6)] for _ in range(17)]
    d['query_support']=batches[0][11:17]
    d['order']=random.Random(831+s).sample(list(arms),6)
    return d
def support_labels(d,j,arm,rev):
    ix=d['batches'][j][:6] if j<16 else d['query_support']
    real=[d['examples'][i][1]^rev for i in ix]
    if arm in 'AF':return real
    if arm=='B':return [v if k==d['revealed'][j] else 2 for k,v in enumerate(real)]
    if arm=='C':return [2]*6
    if arm=='D':return d['noise'][j]
    if arm=='E':return [(int(d['examples'][i][0].split()[1])%2)^(d['seed']%2) for i in ix]
    raise ValueError(arm)
def data():return [one(s) for s in range(8201,8211)]
if __name__=='__main__':(home/'cases.json').write_text(json.dumps(data()))
