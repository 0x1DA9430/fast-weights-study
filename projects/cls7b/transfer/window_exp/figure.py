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
    seedlist=sorted({v['seed'] for v in raw if v['split']=='far' and v['k']=='0'})
    seedlist=[s for s in seedlist if sum(v['split']=='far' and v['seed']==s for v in raw)==12]
    n=len(seedlist)
    lookup={(d['split'],int(d['k'])):d for d in scores}
    def s(name,key='accuracy'):return np.array([float(lookup[name,k][key]) for k in range(12)])
    fig=plt.figure(figsize=(12,8.25),facecolor='white')
    def text(x,y,label,fs,c=navy,w='normal',ha='left'):
        fig.text(x,y,label,color=c,fontsize=fs,weight=w,ha=ha,va='center')
    text(.058,.954,'训练示例可见条数与新数字题准确率',20,navy,'bold')
    text(.058,.905,f'首尾相等判断     /     全新数字     /     {n} 个随机种子     /     每组 16 步更新     /     两种相反标签映射',11.8,sub)
    ax=fig.add_axes([.081,.505,.887,.30])
    x=np.arange(12);ax.set_xlim(-.5,11.5)
    low=min(40,10*int(min(min(s('far','accuracy_lo')),min(s('matched')),min(s('frozen')))//10))
    ax.set_ylim(low-2,103)
    ax.set_yticks(np.arange(low,101,10));ax.set_yticklabels([f'{j}%' for j in range(low,101,10)])
    ax.set_xticks(x)
    for z in ax.spines.values():z.set_visible(False)
    ax.tick_params(axis='both',length=0,pad=7,labelcolor=sub,labelsize=11)
    ax.grid(axis='y',color='#dbe5ea',linewidth=.8)
    ax.set_axisbelow(True)
    ax.axhline(50,color='#93A6B2',linewidth=1,linestyle=(0,(3,3)))
    ax.fill_between(x,s('far','accuracy_lo'),s('far','accuracy_hi'),color=teal,alpha=.14,linewidth=0,zorder=1)
    specs=[('far','只留快权重',teal,'o','-',3.1),('matched','快权重 + 同样条数的示例',orange,'s','-',2.3),('frozen','只给同样条数的示例',grey,'D',(0,(4,3)),1.9)]
    handles=[]
    for name,label,col,m,ls,lw in specs[::-1]:
        h,=ax.plot(x,s(name),lw=lw,linestyle=ls,marker=m,ms=7.7 if name=='far' else 6.3,mfc=col,mec='white',mew=1.05,color=col,label=label)
        handles.append(h)
    fig.legend(handles=handles[::-1],loc='center left',bbox_to_anchor=(.056,.855),frameon=False,ncol=3,fontsize=12.1,labelcolor=navy,handlelength=2.6,columnspacing=2.6)
    text(.526,.437,'训练时每道题可见的示例数',12,navy,ha='center')
    text(.058,.381,'撤掉示例后，各种子的准确率',14,navy,'bold')
    text(.968,.379,'每格 32 次判定，数值为百分比',10.7,sub,ha='right')
    hax=fig.add_axes([.081,.119,.887,.233])
    v={(d['seed'],int(d['k'])):float(d['accuracy']) for d in raw if d['split']=='far'}
    arr=np.array([[v[sid,i] for i in range(12)] for sid in seedlist])
    cmap=LinearSegmentedColormap.from_list('sea',['#FAF3E8','#E7F3F2','#A6D6CF','#368F85','#005B58'])
    hax.imshow(arr,aspect='auto',interpolation='nearest',cmap=cmap,vmin=40,vmax=100)
    hax.set_xticks(x);hax.set_yticks(range(n));hax.set_yticklabels(seedlist)
    hax.set_xticks(np.arange(12)-.5,minor=True);hax.set_yticks(np.arange(n)-.5,minor=True)
    hax.grid(which='minor',linewidth=1.8,color='white')
    hax.tick_params(which='both',length=0,labelcolor=sub,labelsize=10.5,pad=5)
    for a in hax.spines.values():a.set_visible(False)
    for (j,i),val in np.ndenumerate(arr):
        hax.text(i,j,f'{val:.0f}',ha='center',va='center',fontsize=9.5,color='white' if val>=83 else navy)
    text(.058,.042,'阴影为只留快权重时按种子重采样的 95% 逐点区间。水平虚线标出随机猜测水平。',10.5,sub)
    text(.968,.042,'Qwen2.5-7B-Instruct',10.5,sub,ha='right')
    fig.savefig(outfile,dpi=168,facecolor='white')
    plt.close(fig)
def diagnostic(outfile):
    import json
    cuts=json.loads((home/'summary.json').read_text())
    rows=load('models')
    data=[v for v in load('scores') if v['split']=='far']
    f=lambda rs,key:np.array([float(r[key]) for r in rs])
    x=np.arange(12)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),sharey=True)
    ink='#142e43';sub='#496476';dim='#567687';teal='#00756D';orange='#CB5923'
    fig.subplots_adjust(left=.068,right=.974,top=.738,bottom=.233,wspace=.12)
    best=cuts['best']
    names={'log':'对数','linear':'直线','quadratic':'二次'}
    for i,ax in enumerate(axes):
        ax.set_xlim(-.4,11.4)
        lo=min(30,10*int(min(f(data,'trueB').min(),f(data,'trueA').min(),f(rows,best).min())//10))
        ax.set_ylim(lo-1,104);ax.set_xticks(x)
        ax.set_yticks(np.arange(lo,101,10));ax.set_yticklabels([f'{v}%' for v in range(lo,101,10)])
        ax.tick_params(which='both',length=0,pad=5,labelcolor=sub,labelsize=10.5)
        ax.set_xlabel('训练时每道题可见的示例数',color=sub,labelpad=6,fontsize=11)
        ax.grid(axis='y',color='#DBE5EA',lw=.75);ax.set_axisbelow(True)
        ax.axhline(50,color='#93A6B2',linewidth=1,ls=(0,(3,3)))
        for z in ax.spines.values():z.set_visible(False)
    a,b=axes
    a.plot(x,f(rows,'observed'),linestyle='none',marker='o',ms=7.4,mfc=ink,mec='white',color=ink,label='实测均值',zorder=4)
    a.step(x,f(rows,'step'),where='mid',color=orange,lw=2.1,label='两段常数')
    grid=np.linspace(0,11,241)
    if best=='log':
        curve=np.polyval(np.polyfit(np.log1p(x),f(rows,best),1),np.log1p(grid))
    else:curve=np.polyval(np.polyfit(x,f(rows,best),2 if best=='quadratic' else 1),grid)
    a.plot(grid,curve,color=teal,lw=2.2,label=names[best]+'拟合')
    for key,lab,color,marker in [('trueA','相等选 A',teal,'o'),('trueB','相等选 B',orange,'s')]:
        b.plot(x,f(data,key),lw=2.2,color=color,marker=marker,ms=6.4,mec='white',mew=.8,label=lab)
    for ax,title,x0 in zip(axes,['单次跳变与平滑趋势','两种相反标签下的独立作答'],[.064,.545]):
        fig.text(x0,.919,title,ha='left',va='center',fontsize=16,weight='bold',color=ink)
        ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.041,1.004),ncol=3,fontsize=10.7,labelcolor=ink,handlelength=1.5,columnspacing=1.1,handletextpad=.5)
    fig.text(.063,.061,'两图均为撤掉示例后的新数字准确率。左图显示全样本拟合，预测误差另用留一整种子验证。',fontsize=10.8,color=sub)
    fig.savefig(outfile,dpi=168,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    render(home/'fw-window.png')
    diagnostic(home/'fw-window-check.png')
