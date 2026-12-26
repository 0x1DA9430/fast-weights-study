D['evidence']='<div class="strips">'
for k,name,c in [('full','Full document','blue'),('filter','Field selector','blue'),('cls','Hybrid','rust'),('kept','Retained text','rust'),('fast','Fast weights','rust')]:
    x=int(sd['4096','96',k]['correct'])
    D['evidence']+=f'<div><span>{name}</span><div class="strip"><div class="{c}" style="width:{100*x/576:.4f}%"></div></div><b>{x}</b></div>'
D['evidence']+='</div>'
pc=index(mat,'train_min test','columns')
D['prompts']=tab(['Query prefix','A/B','Top token','Copies ?','Copies _'],[[t]+[pct(pc['1',k][z]) for z in ['ab','exact','question','blank']] for k,t in zip(ks+['blank','text'],['None','1 unanswered','2 unanswered','3 unanswered','6 unanswered','11 unanswered','6 with underscores','6 English lines'])])
sr=rows(four,'swap')
D['pairs']='<div class="pairs">'
for s in range(12501,12509):
    sub=[r for r in sr if r['seed']==str(s) and r['arm']=='D' and r['split']=='novel']
    assert len(sub)==12
    D['pairs']+=f'<div><span>{s}</span>'
    for r in sub:
        aa,bb=r['pred_x']=='BA',r['pred_y']=='AB'
        label=escape(r['x']+' → '+r['pred_x']+'    /    '+r['y']+' → '+r['pred_y'])
        D['pairs']+=f"""<span class="duo{' success' if aa and bb else ''}" title="{label}" role="img" aria-label="{label}"><i class="{'hit' if aa else ''}"></i><i class="{'hit' if bb else ''}"></i></span>"""
    D['pairs']+='</div>'
D['pairs']+='</div>'
