"""Render the held-out shape matrix and per-rule diagnostics."""
import os,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
home=Path(__file__).resolve().parent
def font():
    src=Path(os.environ.get('ZH_FONT','msyh.ttc'))
    if src.is_file():
        fm.fontManager.addfont(str(src))
        bold=src.with_name('msyhbd.ttc')
        if bold.is_file():fm.fontManager.addfont(str(bold))
        name=fm.FontProperties(fname=src).get_name()
    else:name='Noto Sans CJK SC'
    plt.rcParams.update({'font.family':[name,'DejaVu Sans'],'font.size':12,'axes.unicode_minus':False})
navy='#173247';grey='#455F71';dark='#006F68';rust='#A34A22';slate='#536C88'
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
tags=['xxx','xxy','xyx','xyy','xyz']
examples=['7 7 7','7 7 2','7 2 7','7 2 2','7 2 5']
labels=['三位全相同','仅前两位相同','仅首尾相同','仅末两位相同','三位全不同']
answers=['B / B','B / A','A / B','A / A','A / A']
def load(stem):
    with (home/(stem+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def render():
    font()
    mat={(r['omit'],r['shape']):float(r['both']) for r in load('matrix') if r['split']=='far' and r['mode']=='R'}
    r={(v['mode'],v['group']):v for v in load('scores') if v['split']=='far'}
    n=r['full','equal']['n_seeds']
    def val(mode,g,m='both'):return float(r[mode,g][m])
    fig=plt.figure(figsize=(12.7,7.85),facecolor='white')
    def text(x,y,s,c=navy,sz=12,w='normal',align='left'):
        fig.text(x,y,s,ha=align,va='center',color=c,fontsize=sz,weight=w)
    text(.044,.94,'训练时缺一种题，模型还能按两条规则答对吗？',sz=21.7,w='bold')
    text(.045,.875,f'全新数字    /    {n} 个种子    /    无示例、无缓存    /    每道题分别测前两位与首尾，相等选 B，不等选 A',grey,12.2)
    L=.218;W=.554;Y=.232;H=.475
    text(.044,.773,'训练时留出的题型',sz=12.3,w='bold')
    text(.044,.734,'每行独立训练',grey,10.6)
    text(.831,.773,'留出损失',sz=12.2,w='bold',align='center')
    text(.831,.734,'百分点',grey,10.4,align='center')
    text(.932,.773,'其余四类',sz=12.2,w='bold',align='center')
    text(.932,.734,'平均双对率',grey,10.4,align='center')
    for j,(q,ans) in enumerate(zip(examples,answers)):
        x=L+W*(j+.5)/5
        text(x,.777,q,navy,14.2,'bold','center')
        text(x,.737,ans,grey,10.6,align='center')
    colors=LinearSegmentedColormap.from_list('pct',['#F0F4F7','#D4E6E6','#A4D6CF','#53A8A2','#147B77','#05464A'])
    a=fig.add_axes([L,Y,W,H])
    v=np.array([[mat[g,h] for h in tags] for g in ['full']+tags])
    im=a.imshow(v,aspect='auto',cmap=colors,vmin=0,vmax=100,interpolation='nearest')
    a.set_xticks([]);a.set_yticks([])
    a.set_xticks(np.arange(-.5,5,1),minor=True);a.set_yticks(np.arange(-.5,6,1),minor=True)
    a.tick_params(which='both',length=0);a.grid(which='minor',color='white',lw=2.6)
    a.spines[:].set_visible(False)
    for i in range(6):
        y=Y+H*(5.5-i)/6
        text(.044,y,'无，五类全见' if not i else labels[i-1],navy if i else dark,12.4,'bold' if not i else 'normal')
        for j in range(5):
            z=v[i,j]
            a.text(j,i,f'{z:.1f}',color=navy if z<70 else 'white',ha='center',va='center',
                    fontsize=13.5,weight='bold' if i==j+1 else 'normal')
        if i:
            g=tags[i-1]
            a.add_patch(Rectangle((i-1-.468,i-.46),.936,.92,fill=False,ec='#E28129',lw=2.45,zorder=4))
            loss=val('full',g)-val('hold',g)
            text(.831,y,f'{loss:+.1f}',rust if loss>0 else dark,12.6,'bold','center')
            text(.932,y,f"{val('kept',g):.1f}%",grey,12.3,align='center')
        else:
            for xx in [.831,.932]:text(xx,y,'—',grey,12,align='center')
    fig.add_artist(Rectangle((.046,.144),.019,.026,fill=False,ec='#E28129',lw=2,transform=fig.transFigure))
    text(.075,.157,'训练未见的题型',sz=11.5)
    text(.359,.157,'两套规则都答对的比例（%）',grey,11.3)
    cb=fig.colorbar(im,cax=fig.add_axes([.61,.153,.348,.013]),orientation='horizontal',ticks=[0,25,50,75,100])
    cb.outline.set_visible(False);cb.ax.tick_params(length=0,labelsize=10,pad=4,colors=grey)
    text(.045,.059,'列标题为测试题示例，字母依次为前两位规则、首尾规则的正确答案。留出损失为首行分数减同列橙框分数。',grey,10.8)
    fig.savefig(home/'fw-shape.png',dpi=164);plt.close(fig)
if __name__=='__main__':render()
