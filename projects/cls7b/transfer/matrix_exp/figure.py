"""Render reproducible scientific figures for the two endpoints."""
import os,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
import numpy as np
home=Path(__file__).resolve().parent
K=[0,1,2,3,6,11]
def font():
    src=Path(os.environ.get('ZH_FONT','msyh.ttc'))
    if src.is_file():
        fm.fontManager.addfont(str(src))
        bold=src.with_name('msyhbd.ttc')
        if bold.is_file():fm.fontManager.addfont(str(bold))
        name=fm.FontProperties(fname=src).get_name()
    else:name='Noto Sans CJK SC'
    plt.rcParams.update({'font.family':[name,'DejaVu Sans'],'font.size':12,'axes.unicode_minus':False})
def read(name):
    with (home/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
navy='#112D41';slate='#435E73';accent='#D77725';teal='#00756D'
def render(folder=home):
    font()
    rows=read('scores')
    scores={(int(x['train']),x['test']):x for x in rows if x['train']!='base'}
    n=int(rows[0]['n_seeds'])
    ramp=LinearSegmentedColormap.from_list('teal',['#F4F7F9','#E0EBF1','#BEDAD9','#74BFB5','#147E7C','#024A4C'])
    fig=plt.figure(figsize=(13.2,8.05),facecolor='white')
    fig.text(.055,.933,'改变测试时的示例数，模型还能判断新题吗？',fontsize=22,weight='bold',color=navy)
    fig.text(.056,.875,f'Qwen2.5-7B-Instruct    /    首尾相等任务    /    {n} 个种子    /    每次 16 步更新    /    示例的答案全部用问号遮住',fontsize=12.5,color=slate)
    for x,field,title,sub in [(.103,'ab','A/B 二选一','只比较 A 和 B，随机猜测为 50%'),(.596,'exact','全词表首个词元','最高分词元须为正确标签，问号也算错')]:
        w=.357;h=.490;bottom=.225
        fig.text(x-.037,.805,title,fontsize=16.2,weight='bold',color=navy)
        fig.text(x-.037,.763,sub,fontsize=11.9,color=slate)
        ax=fig.add_axes([x,bottom,w,h])
        val=np.array([[float(scores[k,str(j)][field]) for j in K] for k in K])
        image=ax.imshow(val,cmap=ramp,interpolation='nearest',aspect='auto',vmin=0,vmax=100)
        ax.set_xticks(range(6),K);ax.set_yticks(range(6),K)
        ax.set_xticks(np.arange(-.5,6,1),minor=True);ax.set_yticks(np.arange(-.5,6,1),minor=True)
        ax.grid(which='minor',color='white',lw=2.4)
        ax.tick_params(which='both',length=0,pad=7,colors=slate)
        ax.spines[:].set_visible(False)
        ax.set_xlabel('测试时可见的示例数',labelpad=8,fontsize=12.2,color=navy)
        ax.set_ylabel('训练时可见的示例数',labelpad=11,fontsize=12.2,color=navy)
        for i in range(6):
            for j in range(6):
                v=val[i,j]
                ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=12.25,
                    weight='normal',color='white' if v>=76 else navy)
            ax.add_patch(Polygon([(i-.46,i-.46),(i-.29,i-.46),(i-.46,i-.29)],color='#F29B3A',lw=0))
    fig.text(.061,.061,'训练与测试条数相同',fontsize=11.2,color=slate)
    fig.add_artist(Polygon([(.047,.079),(.055,.079),(.047,.066)],transform=fig.transFigure,color='#F29B3A',lw=0))
    fig.text(.423,.061,'新数字题准确率（%）',fontsize=11.2,color=slate)
    cb=fig.colorbar(image,cax=fig.add_axes([.59,.068,.354,.014]),orientation='horizontal',ticks=[0,25,50,75,100])
    cb.ax.tick_params(length=0,labelsize=10.4,pad=4,colors=slate);cb.outline.set_visible(False)
    fig.savefig(folder/'fw-matrix.png',dpi=160);plt.close(fig)
if __name__=='__main__':render()
