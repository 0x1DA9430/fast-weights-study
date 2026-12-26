from figure import *
def render_summary(folder=home):
    font()
    summary={x['test']:x for x in read('columns') if x['train_min']=='1'}
    orange='#BC4D16'
    fig=plt.figure(figsize=(13.2,5.8),facecolor='white')
    fig.text(.056,.906,'同一套权重，更换提示后的两种准确率',fontsize=21,weight='bold',color=navy)
    fig.text(.057,.834,'只统计训练时见过示例的五组，组间等权    /    点为均值，线段为按种子重采样的 95% 区间',fontsize=12.2,color=slate)
    fig.text(.086,.738,'测试时给几道问号例题？',fontsize=15,weight='bold',color=navy)
    fig.text(.605,.738,'都给 120 个词元，内容有影响吗？',fontsize=15,weight='bold',color=navy)
    for w,(start,span,keys,labels) in enumerate([(.085,.433,list(map(str,K)),[str(j)+' 条' for j in K]),
                 (.607,.346,['6','blank','text'],['问号例题','下划线例题','普通英文'])]):
        ax=fig.add_axes([start,.21,span,.48])
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_yticks(range(0,101,25),[f'{i}%' for i in range(0,101,25)])
        ax.tick_params(length=0,pad=8,labelsize=11.7,colors=slate)
        ax.set_ylim(-3,105);ax.set_xlim(-.5,len(keys)-.5)
        ax.grid(axis='y',color='#DCE5E9',linewidth=.8)
        for m,c,mark,lab,off in [('ab',teal,'o','A/B 二选一',-.125),('exact',orange,'s','全词表首词元',.125)]:
            def arr(s):return np.array([float(summary[j][m+s]) for j in keys])
            y=arr('');lo=arr('_lo');hi=arr('_hi')
            ax.errorbar(np.arange(len(keys))+off,y,yerr=[y-lo,hi-y],label=lab,
                fmt=mark,color=c,markeredgecolor='white',markeredgewidth=1,ms=8.9,elinewidth=2.3,capsize=0,zorder=5)
    hands=[plt.Line2D([0],[0],color=c,marker=mark,ms=8,lw=0,label=lab) for c,mark,lab in [(teal,'o','A/B 二选一'),(orange,'s','全词表首词元')]]
    fig.legend(handles=hands,loc='lower center',bbox_to_anchor=(.52,.017),ncols=2,frameon=False,labelcolor=navy,fontsize=12.5,handlelength=1)
    fig.savefig(folder/'fw-matrix-controls.png',dpi=160);plt.close(fig)
if __name__=='__main__':render_summary()
