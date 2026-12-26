"""Render reproducible scientific figures for the two endpoints."""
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
def render():
    font()
    with (home/'scores.csv').open(encoding='utf-8-sig') as fp:
        r={(v['source'],v['group'],v['metric']):v for v in csv.DictReader(fp) if v['split']=='far'}
    n=int(r['R','macro','both']['n'])
    fig=plt.figure(figsize=(12.6,8.05),facecolor='white')
    def text(x,y,label,col=navy,size=12,weight='normal',align='left'):
        fig.text(x,y,label,ha=align,va='center',color=col,fontsize=size,weight=weight)
    def val(src,g,m):return float(r[src,g,m]['mean'])
    def pc(src,g,m):return f'{val(src,g,m):.1f}%'
    text(.043,.945,'换一条判定规则，同一道新题还能答对吗？',size=22,weight='bold')
    text(.044,.882,f'Qwen2.5-7B-Instruct    /    无示例、无缓存    /    {n} 个种子    /    全新数字    /    相等选 B，不等选 A',grey,12.3)
    text(.044,.806,'判定条件',size=13,weight='bold')
    text(.323,.806,'A/B 准确率与 95% 区间',size=13,weight='bold')
    sources=[('R','正确监督',dark,'o'),('S','打乱标签',rust,'s'),('base','冻结底座',slate,'D')]
    right=[.747,.839,.932]
    for (key,title,c,m),x in zip(sources,right):text(x,.806,title,c,12,'bold','center')
    measures=[('macro','acc12','只比较前两位'),('macro','acc13','只比较首尾'),('conflict','both','须改判，两次都对'),('agree','both','须保持，两次都对')]
    ax=fig.add_axes([.32,.456,.37,.313])
    ax.set_xlim(-3,103);ax.set_ylim(-.5,3.5)
    ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    ax.tick_params(axis='x',labelsize=10.6,length=0,pad=4,colors=grey)
    ax.set_yticks([]);ax.spines[:].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='x',color='#D6E0E6',lw=.85)
    for i,(g,m,title) in enumerate(measures):
        y=3-i; ypos=.456+.313*(y+.5)/4
        text(.044,ypos,title,size=12.8)
        for j,((src,lab,c,sym),x) in enumerate(zip(sources,right)):
            v=val(src,g,m);w=r[src,g,m];l=float(w['lo']);u=float(w['hi'])
            ax.plot([l,u],[y+.18*(1-j)]*2,c=c,lw=2,solid_capstyle='round')
            ax.scatter([v],[y+.18*(1-j)],color=c,marker=sym,s=43 if j==0 else 26,zorder=4)
            text(x,ypos,f'{v:.1f}%',c,12.4,'bold' if j==0 else 'normal','center')
    def line(y):fig.add_artist(plt.Line2D([.043,.968],[y,y],transform=fig.transFigure,color='#D7E1E7',lw=.8))
    line(.6125);line(.39)
    text(.044,.347,'按题型看两次都答对的比例',size=14,weight='bold')
    text(.95,.347,'只看正确监督组，例子下方依次为前两位、首尾的正确答案',grey,10.7,align='right')
    cols=[('xxy','7 7 2','B → A'),('xyx','7 2 7','A → B'),('xxx','7 7 7','B → B'),('xyy','7 2 2','A → A'),('xyz','7 2 5','A → A')]
    for i,(sh,q,ans) in enumerate(cols):
        x=.046+.186*i;w=.167;center=x+w/2
        v=val('R',sh,'both')
        text(center,.286,q,size=14,weight='bold',align='center')
        text(center,.235,ans,grey,11.6,align='center')
        for length,col in [(1,'#E2EEEC'),(v/100,dark)]:
            fig.add_artist(plt.Rectangle((x,.172),w*length,.022,transform=fig.transFigure,fc=col,ec='none'))
        text(center,.126,pc('R',sh,'both'),dark,14.6,'bold','center')
    text(.044,.049,'每个种子测完全部 64 道新题。上图按答案组合平衡计分，区间按种子重采样。两次指对同一题分别加载两套适配权重。',grey,10.4)
    fig.savefig(home/'fw-rules.png',dpi=165);plt.close(fig)
if __name__=='__main__':render()
