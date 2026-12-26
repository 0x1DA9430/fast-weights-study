import random,itertools
def shape(q):
    a,b,c=q.split()
    return a==b,b==c,a==c
def make(d):
    rng=random.Random(d['seed']+77981)
    seen={x for x,y in d['examples']}
    test={x for x,y in d['tests']['far']}
    orig=[d['examples'][i][0] for bank in d['banks'] for i in bank[-2:]]
    result={'B':orig}
    for key,digits in [('C',d['alphabet']),('D',d['novel'])]:
        pool=[' '.join(map(str,t)) for t in itertools.product(digits,repeat=3)]
        rows=[]
        for x in orig:
            options=[q for q in pool if q not in seen|test and q not in rows and shape(q)==shape(x)]
            rows.append(rng.choice(options))
        result[key]=rows
    return result
def build(d,enc,head,qm):
    rows=make(d)
    out={'A':head}
    for key,items in rows.items():
        for b in range(2):
            out[key+str(b)]=sum([head+enc(x+' =>')+qm+enc('\n') for x in items[b*2:b*2+2]],[])+head
    out['E']=(head+enc('x')+enc(' ')+enc('x')+enc(' ')+enc('x')+enc(' =>')+qm+enc('\n'))*2+head
    for b in range(2):
        tokens=out['B'+str(b)][:-len(head)]
        random.Random(d['seed']*7+b).shuffle(tokens)
        out['F'+str(b)]=tokens+head
    out['G']=sum([enc(f'The library has a {adj} garden where people often sit and read books on sunny days in early spring.\n') for adj in ['small','quiet']],[])+head
    assert all(len(x)==(12 if k=='A' else 52) for k,x in out.items())
    return out
