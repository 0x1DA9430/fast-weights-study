import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from pathlib import Path
import os,csv
import numpy as np
home=Path(__file__).resolve().parent
def load(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def render(outfile):
    font=os.environ.get('ZH_FONT','msyh.ttc')
    if Path(font).is_file():
        fm.fontManager.addfont(font)
        bold=Path(font).with_name('msyhbd.ttc')
        if bold.is_file():fm.fontManager.addfont(str(bold))
        fnt=fm.FontProperties(fname=font).get_name()
    else:fnt='Noto Sans CJK SC'
    plt.rcParams.update({'font.family':[fnt,'DejaVu Sans'],'font.size':12,'axes.unicode_minus':False,'pdf.fonttype':42})
    navy='#142E43';sub='#496476';teal='#00756D';orange='#CB5923';grey='#65758B'
    scores=load('scores');raw=load('clusters')
    lookup={(v['arm'],v['split']):v for v in scores}
    def val(a,g,key='accuracy'):return float(lookup[a,g][key])
    n=int(lookup['A','far']['n'])
    fig=plt.figure(figsize=(12.8,6.65),facecolor='white')
    def txt(x,y,label,fs,c=navy,w='normal',ha='left'):
        fig.text(x,y,label,color=c,fontsize=fs,weight=w,ha=ha,va='center')
    txt(.048,.938,'六条示例里的答案，如何影响快权重迁移？',20,navy,'bold')
    txt(.049,.871,f'首尾相等判断   /   全新数字 A/B 二选一   /   {n} 个随机种子   /   每次 16 步更新   /   A、B 标签反转重测',11.9,sub)
    txt(.049,.767,'训练时的六条示例',13,navy,'bold')
    txt(.238,.767,'撤掉示例后',13,navy,'bold')
    txt(.63,.767,'测试时统一给六道例题',13,navy,'bold')
    txt(.238,.716,'均值与 95% 区间（按种子重采样）',10.8,sub)
    x1=.238;w1=.277;x2=.63;w2=.308;y0=.203;h=.474
    left=fig.add_axes([x1,y0,w1,h]);right=fig.add_axes([x2,y0,w2,h])
    arms=list('ABCDEF')
    labs=['全部正确','只留一个答案','全部遮住答案','随机答案','中间数字奇偶','完全隔离']
    lo=min(40,10*int(min(val(a,'far','accuracy_lo') for a in arms)//10))
    for ax,xmin in [(left,lo),(right,0)]:
        ax.set_xlim(xmin-2,102);ax.set_ylim(5.5,-.5)
        ax.set_xticks(range(xmin,101,10 if ax==left else 20))
        ax.set_xticklabels([str(x)+'%' for x in range(xmin,101,10 if ax==left else 20)])
        ax.set_yticks([])
        ax.tick_params(axis='x',labelcolor=sub,labelsize=10.3,pad=6,length=0)
        for s in ax.spines.values():s.set_visible(False)
        ax.grid(axis='x',color='#E1E9EE',lw=.8)
        ax.set_axisbelow(True)
        ax.axvline(50,color='#829CAF',lw=1.15,ls=(0,(3,3)))
        for i in range(5):ax.axhline(i+.5,color='#EDF1F5',lw=.8)
    for i,(a,label) in enumerate(zip(arms,labs)):
        y=y0+h*(5.5-i)/6
        txt(.049,y,a,12,grey,'bold')
        txt(.078,y,label,12.2,navy)
        avg=val(a,'far');l=val(a,'far','accuracy_lo');u=val(a,'far','accuracy_hi')
        left.hlines(i,l,u,color=teal,lw=2.3,zorder=3)
        left.vlines([l,u],i-.081,i+.081,color=teal,lw=1.7,zorder=4)
        left.plot(avg,i,'o',mec='white',mew=1.2,ms=9.4,mfc=teal,zorder=5)
        txt(.582,y,f'{avg:.1f}%',12,teal,'bold','right')
        p=val(a,'good');q=val(a,'bad')
        right.hlines(i,p,q,color='#BFCFD8',lw=2.0,zorder=3)
        right.plot(p,i,'o',ms=8.8,mfc='#275B9D',mec='white',mew=1.0,zorder=5)
        right.plot(q,i,'s',ms=7.9,mfc=orange,mec='white',mew=1,zorder=4)
    handles=[Line2D([],[],marker='o',ls='none',ms=8.5,color='#275B9D',label='给正确答案'),Line2D([],[],marker='s',ls='none',ms=7.5,color=orange,label='给相反答案')]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.608,.716),frameon=False,ncol=2,fontsize=11,labelcolor=navy,handlelength=1.2,handletextpad=.35,columnspacing=1.55)
    txt(.049,.094,'两图均按训练时的标签映射评分。右图只反转查询示例的答案，模型权重保持不变。虚线为随机猜测水平。',10.6,sub)
    txt(.049,.051,'A–E 组均可见六条，F 组输入长度相同，但禁止读取六条示例。',10.6,sub)
    txt(.95,.051,'Qwen2.5-7B-Instruct',10.7,sub,ha='right')
    fig.savefig(outfile,dpi=175,facecolor='white')
    plt.close(fig)
if __name__=='__main__':render(home/'fw-six.png')
