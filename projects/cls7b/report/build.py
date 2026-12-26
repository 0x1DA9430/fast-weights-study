from pathlib import Path
from html import escape
from collections import Counter
import csv,json,base64,zipfile,io,hashlib,re,statistics,os
from itertools import product
base=Path(__file__).resolve().parent.parent
res=Path.home()/'ai'/'outputs'
dst=Path(os.environ['win'])/'fast-weights.html'
study=res/'cls-study/summary'
initial=res/'cls-transfer/summary'
tr=base/'transfer'
fact,ctx,window,six,mat,rule,shape,four=[tr/z for z in 'factorial context_exp window_exp six_info matrix_exp rule_switch shape_holdout four_final'.split()]
def rows(root,file='scores'):
    with (root/(file+'.csv')).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def index(root,keys,name='scores'):
    r=rows(root,name)
    z={tuple(a[k] for k in keys.split()):a for a in r}
    assert len(z)==len(r)
    return z
def pct(x):return f'{float(x):.1f}%'
def num(x):return f'{float(x):.1f}'
def tab(header,body,cls='',label=None):
    th=''.join(f'<th scope="col">{a}</th>' for a in header)
    t='<div class="tbl '+cls+'"><table'+(' aria-label="'+label+'"' if label else '')+'><thead><tr>'+th+'</tr></thead><tbody>'
    for row in body:
        assert len(row)==len(header)
        t+='<tr><th scope="row">'+str(row[0])+'</th>'+''.join(f'<td>{a}</td>' for a in row[1:])+'</tr>'
    return t+'</tbody></table></div>'
def hold(r,s):return data['far',r,s]['both']
data=index(shape,'split mode group')
patterns=['xxx','xxy','xyx','xyy','xyz']
digs=['777','772','727','722','725']
def triple(idx):
    x=digs[idx]
    arcs=['M14 17 Q44 -11 74 17 M14 17 Q29 1 44 17 Q59 1 74 17','M14 17 Q29 0 44 17','M14 17 Q44 -9 74 17','M44 17 Q59 0 74 17',''][idx]
    return f'<svg aria-label="{" ".join(x)}" role="img" viewBox="0 0 88 50" class="trip"><path d="{arcs}" stroke="currentColor" stroke-width="1.45" fill="none"/>'+''.join(f'<text x="{14+30*j}" y="44" text-anchor="middle">{dig}</text>' for j,dig in enumerate(x))+'</svg>'
D={}
cols=''
for i,pat in enumerate(patterns):
    l,r=[float(hold(k,pat)) for k in ['full','hold']]
    cols+='<div class="barpair">'
    for t,c in [(l,'blue'),(r,'rust')]:
        cols+=f'<div class="bar {c}" style="--val:{t}%"><b>{t:.1f}</b></div>'
    cols+=triple(i)+'</div>'
D['hero']=cols
D['shapeTable']=tab(['Input','Target','Full','Held out','Shuffled','Base','Other four¹'],[['<code>'+' '.join(x)+'</code>',y]+[pct(hold(k,p)) for k in ('full','hold','noise','base','kept')] for x,y,p in zip(digs,['BB','BA','AB','AA','AA'],patterns)],'wide')
for k in ['full','hold','kept','noise','base']:print(k,hold(k,'equal'),hold(k,'conflict'))
D['weightings']=tab(['Weighting','Full','Held out','Shuffled','Base'],[[label]+[pct(hold(k,pat)) for k in ['full','hold','noise','base']] for label,pat in [('Five patterns','equal'),('Four answer pairs','pair_balanced'),('All 64 inputs','natural')]])
def heat(val):
    u=float(val)/100
    a=[244,246,250];b=[31,72,163]
    bg=','.join(str(round(x*(1-u)+y*u)) for x,y in zip(a,b))
    return f'background:rgb({bg});color:{"white" if u>.585 else "#10203b"}'
def matrix(left,top,values,corner,diag=False):
    tt=f'<table class="heat"><thead><tr><th>{corner}</th>'+''.join(f'<th scope="col">{v}</th>' for v in top)+'</tr></thead><tbody>'
    for i,(name,line) in enumerate(zip(left,values)):
        tt+=f'<tr><th scope="row">{name}</th>'
        for j,v in enumerate(line):
            tt+=f'<td style="{heat(v)}"'+(' class="omit"' if diag and j==i else '')+f'>{num(v)}</td>'
        tt+='</tr>'
    return tt+'</tbody></table>'
hm=index(shape,'split mode omit shape','matrix')
D['holdout']=matrix(patterns,patterns,[[hm['far','R',x,y]['both'] for y in patterns] for x in patterns],'Omit ↓',True)
ma=index(mat,'train test')
ks=['0','1','2','3','6','11']
for key in ['ab','exact']:D[key]=matrix(ks,ks,[[ma[x,y][key] for y in ks] for x in ks],'Train ↓')
# Horizontal paired graph of two opposing effects
sd=index(study,'length records condition')
D['capacity']=tab(['Records','Full text','Hybrid','Hybrid correct','Fallback flags'],[[q,pct(sd['4096',q,'full']['accuracy_pct']),pct(sd['4096',q,'cls']['accuracy_pct']),f"{r['correct']} / {r['q']}",f"{r['escalations']} / {r['q']}"] for r in rows(study,'diagnostics') if r['length']=='4096' for q in [r['records']]])
D['strategy']=tab(['Memory available','Correct / 576','Accuracy'],[[name,r['correct'],pct(r['accuracy_pct'])] for k,name in [('full','Full document'),('cls','Hybrid CLS-v2'),('kept','Retained tokens alone'),('fast','Fast weights alone'),('empty','Question alone'),('tail','Length-matched document tail'),('spans','Raise span cap to 48'),('tokens','Raise token cap to 3,072'),('both','Raise both caps'),('filter','Select matching rows by field name')] for r in [sd['4096','96',k]]])
lines=rows(study,'linebreaks')
D['format']=tab(['16K layout','Full','Hybrid','Value kept','Flags'],[[name]+[sum(int(row[key]) for row in lines if row['style']==m) for key in ['full','cls','retained','flag']] for m,name in [('original','Records on separate lines'),('short','One sentence per line'),('flat','Single paragraph'),('unmasked','Separate lines, filter off'),('rescue','Paragraph, filter off')]])
def curves(series,labels,ylow=40):
    # Statically render wide and narrow SVGs from unrounded measurements.
    both=''
    for w,h,css in [(840,312,'desktop'),(390,277,'mobile')]:
        l,r,t,b=48,w-19,18,h-37
        reg=range(ylow,101,10 if ylow>0 else 20)
        def Y(v):return t+(b-t)*(100-float(v))/(100-ylow)
        def X(i):return l+(r-l)*i/(len(labels)-1)
        u=f'<svg viewBox="0 0 {w} {h}" class="plot {css}" aria-hidden="true">'
        for val in reg:
            y=Y(val)
            u+=f'<path d="M{l-2} {y:.1f}H{r+3}" class="grid"/><text x="{l-12}" y="{y+4:.1f}" text-anchor="end">{val}%</text>'
        for i,name in enumerate(labels):u+=f'<text text-anchor="middle" x="{X(i):.1f}" y="{b+25}">{name}</text>'
        for k,points in series:
            pts=' '.join(f'{X(i):.2f},{Y(p):.2f}' for i,p in enumerate(points))
            u+=f'<polyline points="{pts}" class="trace {k}"/>'
            for i,p in enumerate(points):
                x,y=X(i),Y(p)
                if k=='rust':u+=f'<rect x="{x-3.6:.2f}" y="{y-3.6:.2f}" width="7.2" height="7.2" class="point {k}"/>'
                else:u+=f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.1" class="point {k}"/>'
        both+=u+'</svg>'
    return both
win=index(window,'k split')
D['sweep']=curves([(col,[win[str(i),k]['accuracy'] for i in range(12)]) for col,k in [('grey','frozen'),('rust','matched'),('blue','far')]],range(12))
D['sweepTable']=tab(['Visible <i>k</i>','Weights only','Give <i>k</i>','Give 11','Base + <i>k</i>','AUC¹'],[[k]+[pct(win[k,s]['accuracy']) for s in ['far','matched','full','frozen']]+[num(win[k,'far']['auc'])] for k in map(str,range(12))])
sixdata=index(six,'arm split')
D['hints']=tab(['Visible during training','None','Matched','Correct','Reversed'],[[name]+[pct(sixdata[k,s]['accuracy']) for s in ['far','matched','good','bad']] for k,name in zip('ABCDEF',['Six correct labels','One label, five ?','Six question marks','Random labels','Middle digit parity','Rows blocked'])])
ct=index(ctx,'arm split')
D['steps']=tab(['Updates','Other rows','Alone','With 11','Both mappings¹'],[[u,v,pct(ct[k,'far']['accuracy']),pct(ct[k,'restored']['accuracy']),ct[k,'far']['both']+' / 128'] for k,u,v in [('base','0','Frozen'),('A','2','Visible'),('B','2','Blocked'),('C','16','Visible'),('D','16','Blocked')]])
fa=index(fact,'mode task split arm')
D['factorial']=tab(['Training schedule','Sequence<br>cap on','Sequence<br>cap off','Answer<br>cap on','Answer<br>cap off'],[[s]+[pct(fa[m,q,'far',k]['acc']) for k in 'ABCD'] for s,m,q in [('2 steps · equality','original','match'),('2 steps · order','original','order'),('16 steps · equality','independent','match')]])
for key,name,splits,methods,header in [('basecase','scores',['match','order','cue'],['fw','full','cls'],['Probe','Weights only','Full prompt','Hybrid']),
 ('extra','extra_scores',['match','order','cue'],['long','supervised','shuffled','full'],['Probe','More steps','Supervised','Shuffled¹','Full prompt'])]:
    a=index(initial,'task split method',name)
    D[key]=tab(header,[[label]+[pct(a[task,'far',m]['accuracy']) for m in methods] for task,label in zip(splits,['First = third','First > third','First digit cue'])])
cross=index(initial,'task split method','cross_scores')
D['cross']=tab(['Test input','Original','Supervised','Shuffled','Full prompt','Top token¹'],[[label]+[pct(cross['match',k,m]['accuracy']) for m in ['fw','supervised','shuffled','full']]+[pct(cross['match',k,'supervised']['exact_pct'])] for k,label in [('digits','New digits'),('letters','New letters'),('repeat_digits','Digits · one pair'),('repeat_letters','Letters · one pair')]])
rd=index(rule,'split source group metric')
D['switch']=tab(['New digits','Supervised','Shuffled','Frozen'],[[label]+[pct(rd['far',a,k,m]['mean']) for a in ['R','S','base']] for label,k,m in [('Compare 1 &amp; 2','macro','acc12'),('Compare 1 &amp; 3','macro','acc13'),('Both correct · conflict','conflict','both'),('Both correct · agreement','agree','both'),('Both correct · balanced','macro','both')]])
fd=index(four,'arm split')
D['four']=tab(['Test','Ambiguous','With counterexamples'],[[name]+[f"{pct(fd[a,k]['both'])} <small>{fd[a,k]['hits']}/{fd[a,k]['n']}</small>" for a in ['W','D']] for name,k in [('Training items','train'),('Familiar pattern, new digits','matched'),('Held out, new digits','novel'),('Held out, familiar digits','old')]])
cl=rows(four,'clusters')
D['seeds']=tab(['Seed','Ambiguous','Disambiguated','Change, pp'],[[row['seed'],pct(row['W_novel']),pct(row['D_novel']),f"{float(row['gain']):+.1f}"] for row in cl])
print('Created',list(D))
def archive():
    members={}
    for p in sorted((res/'cls7b').glob('*.json')):
        obj=json.loads(p.read_text())
        if 'metadata' in obj:
            obj['metadata']['model_id']='Qwen/Qwen2.5-7B-Instruct'
            assert list(i['passed'] for i in obj['gates'].values())==[True,True,False,True,True,True]
        else:assert all(x['compressed_ok'] and x.get('full_ok',True) for x in obj['rows'])
        members['01-benchmark/'+p.name]=json.dumps(obj,indent=2,ensure_ascii=False).encode()
    choices=[(study,'02-retrieval','scores paired diagnostics profiles linebreaks density holdout single documents'),
        (initial,'03-transfer','scores tests clusters diagnostics extra_scores extra_clusters extra_diagnostics cross_scores cross_clusters order_shortcut order_one_digit exploration'),
        (fact,'04-loss','scores effects clusters'),(ctx,'05-steps','scores effects directions clusters'),
        (window,'06-window','scores models adjacent paired clusters cv exploratory exploratory_cv'),
        (six,'07-labels','scores contrasts clusters top_tokens switches pattern_summary'),
        (mat,'08-prompt','scores columns contrasts clusters banks extra'),
        (rule,'09-rule','scores contrasts clusters'),(shape,'10-holdout','scores matrix tests clusters diagnostics'),
        (four,'11-four','scores tests clusters by_seed fitting swap paired questions')]
    for loc,name,items in choices:
        for f in items.split():
            p=loc/(f+'.csv')
            members[name+'/'+p.name]=p.read_bytes()
    for f in ['cases.json','rules.json']:
        members['11-four/'+f]=(four/f).read_bytes()
    members['README.txt']=Path('key.txt').read_bytes()
    assert all(str(Path.home()).encode() not in b and b'Users'+bytes([92]) not in b for b in members.values())
    members['SHA256SUMS.txt']=''.join(hashlib.sha256(v).hexdigest()+'  '+n+'\n' for n,v in sorted(members.items())).encode()
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,v in members.items():z.writestr(zipfile.ZipInfo(k,(2026,12,26,0,0,0)),v,compress_type=zipfile.ZIP_DEFLATED)
    buf.seek(0)
    with zipfile.ZipFile(buf) as z:assert z.testzip() is None and len(z.namelist())==len(members)
    print(len(members),'files',len(buf.getvalue()))
    return base64.b64encode(buf.getvalue()).decode()
exec(Path("extras.py").read_text())
D['data']=archive()
D['css']=Path('style.css').read_text()
D['js']=Path('page.js').read_text()
page=re.sub(r'\{\{(\w+)\}\}',lambda m:D[m.group(1)],Path('report.html').read_text())
assert not re.findall(r'\{\{\w+\}\}',page)
assert all(int(r['n'])==8 for r in rows(four,'tests'))
assert len(rows(four,'questions'))==10400
assert sum(int(r['all_four']) for r in rows(four,'swap') if r['arm']=='D' and r['split']=='novel')==1
assert {r['seed'] for r in cl}==set(map(str,range(12501,12509)))
assert {r['choice'] for r in rows(four,'questions') if r['seed']=='12503' and r['arm']=='D' and r['part']=='far' and r['pattern'] in ['aaba','abaa']}=={'AB'}
assert len([r for r in rows(initial,'trials') if r['method']=='fw'])==3456
assert not any('NaN' in x for x in D.values() if len(x)<30000)
Path('preview.html').write_text(page)
dst.write_bytes(Path('preview.html').read_bytes())
assert dst.read_text()==page
print(dst,len(page))
