from dataset import *
variants=['digits','letters','repeat_digits','repeat_letters']
def challenge(seed):
    d=generate('match',seed)
    rng=random.Random(seed+10991)
    digits=d['novel']
    letters=rng.sample(list('CDEFGHIJKLMNOPQRSTUVWXYZ'),4)
    code=dict(zip(map(str,digits),letters))
    def translate(rows):
        return [[' '.join(code[a] for a in x.split()),b] for x,b in rows]
    hard=[]
    pairs=rng.sample(list(itertools.combinations(digits,2)),4)
    for i,(a,b) in enumerate(pairs):
        for u,v in [(a,b),(b,a)]:
            hard.extend([[f'{u} {v} {u}',1],[f'{u} {u} {v}' if i%2==0 else f'{u} {v} {v}',0]])
    rng.shuffle(hard)
    far=d['tests']['far']
    d['tests']=dict(zip(variants,[far,translate(far),hard,translate(hard)]))
    from collections import Counter
    for k,v in d['tests'].items():
        assert len(set(a for a,b in v))==len(v)==16
        assert all(b==int(a[0]==a[4]) for a,b in v)
        if k.startswith('repeat'):assert all(len(set(a.split()))==2 for a,b in v)
        for j in [0,2,4]:assert Counter(a[j] for a,b in v if b)==Counter(a[j] for a,b in v if not b)
    return d
if __name__=='__main__':
    Path('cross-cases.json').write_text(json.dumps([challenge(s) for s in range(4201,4207)],indent=1))
