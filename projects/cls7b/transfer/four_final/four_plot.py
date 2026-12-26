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
def read(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def render():
    font()
    from matplotlib.lines import Line2D
    sc={(r['arm'],r['split']):float(r['both']) for r in read('scores')}
    seeds=read('clusters')
    diag=[v for v in read('swap') if v['arm']=='D' and v['split']=='novel']
    assert len(seeds)==8 and len(diag)==96
    fig=plt.figure(figsize=(12.4,7.45),facecolor='white')
    def tx(x,y,t,size=12,c=navy,b='normal',ha='left'):
        fig.text(x,y,t,color=c,fontsize=size,fontweight=b,ha=ha,va='center')
    def rule(y):
        fig.add_artist(Line2D([.045,.96],[y,y],lw=.95,color='#D9E2E7',transform=fig.transFigure))
    tx(.045,.934,'四位数规则学习  |  补入反例后，模型能跟着位置改变答案吗？',19,navy,'bold')
    tx(.045,.873,'Qwen2.5-7B-Instruct   /   8 个种子，32 次独立适配   /   同一道题按两条规则都答对，才计入双对率',12,grey)
    rule(.828)
    tx(.045,.773,'不同测试条件的双对率',14,navy,'bold')
    tx(.045,.721,'■  保留歧义',11,slate,'bold');tx(.190,.721,'■  加入反例',11,dark,'bold')
    tx(.556,.773,'新结构双对率的变化',14,navy,'bold')
    tx(.556,.721,'加入反例减去保留歧义，单位为百分点',11,grey)
    ax=fig.add_axes([.153,.344,.333,.328]);bx=fig.add_axes([.628,.344,.304,.328])
    for a in (ax,bx):
        a.spines[:].set_visible(False);a.tick_params(length=0,pad=7,labelsize=10.5,colors=grey)
        a.grid(axis='x',color='#DFE7EB',linewidth=.75);a.set_axisbelow(True)
    ax.set_xlim(0,100);ax.set_xticks([0,25,50,75,100],labels=['0','25','50','75','100%'])
    ax.set_ylim(-.5,2.5);ax.set_yticks([2,1,0],labels=['训练原题','熟悉结构\n新数字','全新结构\n新数字'])
    for j,k in enumerate(('train','matched','novel')):
        for arm,dy,clr in [('W',.17,slate),('D',-.17,dark)]:
            x=sc[arm,k];y=2-j+dy
            ax.barh(y,x,.271,color=clr)
            ax.text(x+2,y,f'{x:.1f}%',va='center',ha='left',color=clr,fontsize=11.2,fontweight='bold')
    bx.set_xlim(-11,61);bx.set_ylim(-.5,7.5);bx.set_xticks([-10,0,10,20,30,40,50,60])
    bx.set_yticks(range(7,-1,-1),labels=[r['seed'] for r in seeds])
    bx.axvline(0,color='#9EAFBB',lw=1)
    for i,r in enumerate(seeds):
        v=float(r['gain']);c=dark if v>0 else rust if v<0 else slate
        bx.plot([0,v],[7-i,7-i],lw=2.6,color=c)
        bx.scatter([v],[7-i],s=44,marker='o' if v>0 else 'D' if v<0 else 's',color=c,zorder=3)
        bx.text(max(0,v)+2.1,7-i,f'{v:+.1f}' if v else '0',va='center',color=c,fontsize=10.8,fontweight='bold')
    tx(.045,.249,'新结构平均提高 8.9 个百分点，4 轮提高、3 轮持平、1 轮下降。校正后 p = 0.375。',11.8,grey)
    rule(.207)
    tx(.045,.159,'补充检查   /   交换第二、三位',13,navy,'bold')
    tx(.045,.103,'7 7 2 7   应答  B、A      →      7 2 7 7   应答  A、B',12,grey)
    tx(.562,.143,f"{sum(int(r['all_four']) for r in diag)} / {len(diag)}  对",21,dark,'bold')
    tx(.713,.145,'加入反例后，两题的四次判断全对',11.4,navy)
    tx(.045,.049,'每个种子 12 对新数字题。唯一全对的一对中，有两次 A、B 得分相同，按预设取 A。',10.6,grey)
    fig.savefig(home/'fw-four.png',dpi=175)
    plt.close(fig)
if __name__=='__main__':render()
