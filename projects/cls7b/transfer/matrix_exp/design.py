from pathlib import Path
import sys,json,hashlib,random
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent))
from dataset import generate
K=[0,1,2,3,6,11]
P=K[1:]
def one(s):
    d=generate('match',s)
    rng=random.Random(791+s); batches=[]
    for ep in range(4):
        perm=rng.sample(range(48),48)
        rows=[perm[i:i+12] for i in range(0,48,12)]
        batches.extend([rows[j-1][:11]+rows[j] for j in range(4)])
    assert all(len(ix)==len(set(ix))==23 for ix in batches)
    d['batches']=batches
    q=random.Random(22447+s).sample(range(48),22)
    d['banks']=[q[:11],q[11:]]
    d['order']=random.Random(831+s).sample(K,len(K))
    return d
def data():return [one(s) for s in range(9201,9211)]
def check():
    for line in (home/'locked.sha256').read_text().splitlines():
        h,f=line.split()
        assert hashlib.sha256((home/f).read_bytes()).hexdigest()==h,f
    assert data()==json.loads((home/'cases.json').read_text())
if __name__=='__main__':(home/'cases.json').write_text(json.dumps(data()))
