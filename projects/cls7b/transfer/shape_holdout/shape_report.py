"""Regenerate the tables for the five-fold holdout report from the scored CSV files."""
from shape_score import read,shapes,home
from statistics import mean
labels=['三位相同','仅前两位相同','仅首尾相同','仅末两位相同','三位全异']
example=['7 7 7','7 7 2','7 2 7','7 2 2','7 2 5']
answers=['B / B','B / A','A / B','A / A','A / A']
def pc(v):return f"{float(v):.1f}%"
def signed(v):return f"{float(v):+.1f}"
def ci(r,m='both'):return f"{pc(r[m])} [{float(r[m+'_lo']):.1f}, {float(r[m+'_hi']):.1f}]"
def gap(r):return f"{signed(r['difference'])} [{signed(r['lo'])}, {signed(r['hi'])}]"
def records():
    r={(t['split'],t['mode'],t['group']):t for t in read('scores')}
    e={(t['split'],t['mode'],t['group'],t['metric']):t for t in read('diagnostics')}
    t={q['test']:q for q in read('tests')}
    return r,e,t
def build():
    sc,e,tests=records()
    fits=read('fits');units=read('clusters')
    n=int(sc['far','hold','equal']['n_seeds'])
    def r(a,g='equal',p='far'):return sc[p,a,g]
    def rate(a,g='equal',m='both',p='far'):return pc(r(a,g,p)[m])
    def diag(a,m,p='far',g='equal'):return pc(e[p,a,g,m]['mean'])
    def point(a,m,p='far',g='equal'):return signed(e[p,a,g,m]['mean'])
    output=[]
    def add(text):output.append(text+'\n')
    def table(headers,rows):
        output.append('| '+' | '.join(headers)+' |')
        output.append('|:---|'+'---:|'*(len(headers)-1))
        for row in rows:
            assert len(row)==len(headers)
            output.append('| '+' | '.join(map(str,row))+' |')
        output.append('')
    add('# 留出整个题型后，Fast Weights 还能迁移吗？')
    add(f'Qwen2.5-7B-Instruct　·　监督式快权重　·　{n} 个新种子　·　{len(fits)} 次适配　·　无示例、无缓存测试')
    assert n==12 and len(fits)==264
    add(f"**可以把熟悉的题型迁移到新数字，但没有稳定地把位置规则推广到缺失的题型。** 同一道新题在两条规则下都答对才计分。按五种结构等权，完整训练为 {rate('full')}，整类留出为 {rate('hold')}，下降 {float(tests['full-hold_equal']['difference']):.1f} 个百分点。留出模型在其余四类上的平均成绩为 {rate('kept')}。")
    add(f"最有区分力的是两条规则要求相反答案的题。完整训练时有 {rate('full','conflict')} 两次都对，整类留出后仅 {rate('hold','conflict')}。即使换回训练中出现过的数字，缺失结构的冲突题也只有 {rate('hold','conflict','both','old')} 两次都对。")
    add(f"**对上轮结论的修正。** 上一轮五种结构都已见过，按四种正确答案对平衡的双对率为 79.7%。本轮新种子的完整组按同样口径为 {rate('full','pair_balanced')}，留出组为 {rate('hold','pair_balanced')}。旧结果得到复现，但它只证明了熟悉结构中更换数字后的迁移。")
    add('![五种题型轮流留出后的双对率](fw-shape.png)')
    add('## 1　怎样把换数字与换结构分开')
    add('每个种子抽六个训练数字，另四个作为未见数字。每条规则单独适配。第一条比较第 1、2 位，第二条比较第 1、3 位，相等选 B，不等选 A。不给规则名称。测试时只保留统一说明与当前题，逐题独立评分。')
    add('完整组在适配时看过五种相等结构。留出组从第一步起彻底排除其中一类。两组都测相同的 64 道未见数字题。下面的**双对率**要求同一道题在分别加载两条规则的权重后，两次 A/B 判断都正确。平分取 A。每一类内先按题平均，主汇总再按五类等权。每一行留出结果来自独立适配，五行合计不能当作一个模型的测试结果。')
    table(['留出题型举例','答案 12 / 13','完整双对','留出双对 [95% 区间]','打乱双对','冻结底座','其余四类双对'],
          [[example[i],answers[i],rate('full',g),ci(r('hold',g)),rate('noise',g),rate('base',g),rate('kept',g)] for i,g in enumerate(shapes)]+
          [['五类等权','—',rate('full'),ci(r('hold')),rate('noise'),rate('base'),rate('kept')]])
    add('表中“其余四类”使用同一折的留出模型，对训练时出现过的四种结构在新数字上等权评分。打乱组使用该折相同的训练输入，答案经约束打乱。冻结底座没有规则信息，在同一道题上两次预测必然相同。')
    add(f"五类等权时，留出模型在其余四类得 {rate('kept')}，完整模型在对应四类得 {rate('full_kept')}。留出使目标类下降 {float(e['far','delta','equal','loss']['mean']):.1f} 个百分点，其余四类平均变化 {signed(-float(e['far','delta','equal','other_loss']['mean']))} 个百分点。此为描述性比较，保留题型的训练频次可能上升。")
    add('## 2　模型给缺失题型选了什么答案')
    add('在指定规则下，每种形态内的正确标签固定。例如只猜 A 就可以在末两位相等和三位全异上得到满分。下表前两列得分分别是单条规则的正确率，后四列是同题两次预测的具体组合，第一位字母代表前两位规则。')
    table(['题型','正确组合','前两位正确','首尾正确','答 AA','答 AB','答 BA','答 BB'],
          [[example[i],answers[i].replace(' / ','' )]+[rate('hold',g,m) for m in ['acc12','acc13','AA','AB','BA','BB']] for i,g in enumerate(shapes)])
    add('最能区分两条规则的是 7 7 2 和 7 2 7 这种冲突题。前者应答 BA，后者应答 AB。对另三种答案一致的形态，还要检查正确答案是 A 还是 B。')
    table(['训练条件','冲突题双对','一致题双对','应答 B 时选对','应答 A 时选对','两次都选 A','全词表双对'],
        [[name,rate(a,'conflict'),rate(a,'agree'),diag(a,'positive'),diag(a,'negative'),diag(a,'AA_rate'),rate(a,'equal','both_exact')] for a,name in [('full','五类全见'),('hold','整类留出'),('noise','留出并打乱'),('base','冻结底座')]])
    add('正确答案为 B 的四种“题型与规则”组合各占四分之一，正确答案为 A 的六种组合各占六分之一。该分解为追加的描述性分析。全词表双对要求两次首选词元都严格命中带前导空格的正确标签，未检查后续生成。')
    conflict=[x for x in read('trials') if x['split']=='far' and x['mode']=='R' and x['shape'] in ('xxy','xyx') and x['omit']==x['shape']]
    count=len(conflict);correct=sum(int(x['both']) for x in conflict)
    aa=sum(x['answer']=='AA' for x in conflict)
    add(f"在 {count} 次新数字冲突题配对记录中，整类留出后只有 {correct} 次双对，{aa} 次两条规则都选 A。剩下的 {count-aa-correct} 次虽然改了答案，方向却反了。12 个种子可能共享某些题目，不能把这些记录当作 {count} 个独立样本。")
    add('以 7 7 2 为例。若所有仅前两位相同的题都被拿掉，前两位规则训练中选 B 的样例就只剩三位全同。此时“前两位相同选 B”和“只有三位全同才选 B”在训练集上给出完全相同的答案。测试 7 7 2 才能区分这两种解释。当前表现更接近后者，但仅凭输出无法唯一还原模型内部的策略。')
    add('同理，三位全异这类留出后得分很高，但它的目标恰好是 AA，冻结底座在这类题上也能达到 100%。不能把这一个高分作为掌握抽象规则的证据。')
    add('## 3　训练中见过这些数字，能否补回缺失结构')
    table(['留出题型','旧数字题数','旧数字双对','新数字题数','新数字双对','旧减新（百分点）'],
         [[example[i],[6,30,30,30,120][i],rate('hold',g,'both','old'),[4,12,12,12,24][i],rate('hold',g),point('hold','both','old-far',g)] for i,g in enumerate(shapes)]+
         [['五类等权',216,rate('hold','equal','both','old'),64,rate('hold'),point('hold','both','old-far')]])
    add('旧数字下也只取训练完全排除的那一类。两套测试分别穷举所有三元组，表中行的题数是每个种子每类的题数。旧数字的其它题型可能含有训练原题，不计入这一比较。')
    add('### 计分权重敏感性')
    table(['新数字双对率','完整','留出','打乱','冻结底座','两条规则都猜 A'],
        [[label]+[rate(a,g) for a in ['full','hold','noise','base']]+[constant] for g,label,constant in [
            ('equal','五种结构等权（主指标）','40.0%'),('pair_balanced','四种正确答案对等权（上轮口径）','25.0%'),
            ('natural','按 64 题自然频率','56.2%')]])
    add('自然频率下 36/64 道题应答 AA。上一轮的平衡方式将 AA、AB、BA、BB 各计四分之一，本轮主问题关注五种结构，因此预先改为五类等权。应在本轮配对的完整组与留出组之间比较。')

    add('## 4　预设检验与种子间差异')
    add('每个种子先计算同一道题在两套规则下都答对的比例，再做形态平均并取条件间的配对差。正值表示左侧高于右侧，单位为百分点。置信区间按完整种子有放回重采样 20,000 次，取 2.5% 与 97.5% 分位。区间是逐项的，没有多重校正。如果所有种子的观测都是零，经验重采样区间也会退化成 [0, 0]，这不代表真实成功概率必然为零。')
    names=['五类平均，完整 − 留出','五类平均，留出 − 打乱']+[x+'，完整 − 留出' for x in labels]+['冲突题，留出 − 打乱']
    table(['对比','差值 [95% 区间]','正 / 平 / 负','原始 p','Holm p'],
        [[name,gap(t),f"{t['positive']} / {t['tie']} / {t['negative']}",f"{float(t['raw_p']):.5f}",f"{float(t['holm_p']):.5f}"] for name,t in zip(names,tests.values())])
    add(f'双侧配对符号翻转检验枚举 {2**n:,} 种符号组合。对八项检验统一做 Holm 校正，以 0.05 为阈值。未达到阈值不能解释为效果相同。推断单位为随机种子，不把每个三元组当成独立重复。')
    add('12 个种子都出现整类留出后平均分下降。逐类看，除三位全异外，其余四类的下降均通过多重校正。五类平均下，留出组与打乱组没有检出显著差异，不能据此证明等效。冲突题上，留出组低于打乱组，说明错误有方向性。打乱组的偶然命中不代表掌握了规则。')
    tab={(int(u['seed']),u['mode'],u['group']):pc(u['both']) for u in units if u['split']=='far'}
    table(['种子','完整','整类留出','打乱','留出冲突题','同折其余四类'],
      [[s,tab[s,'full','equal'],tab[s,'hold','equal'],tab[s,'noise','equal'],tab[s,'hold','conflict'],tab[s,'kept','equal']] for s in sorted(set(k[0] for k in tab))])
    add('## 5　训练预算、检查和局限')
    def average(suffix,mode,k):return mean(float(f[k]) for f in fits if f['model'][0]==mode and f['model'].endswith('_'+suffix))
    table(['被留出的形态','不同训练题数','训练首轮','训练末轮','打包后训练行','新数字留出双对'],
       [[(labels[shapes.index(g)] if g!='full' else '无'),str(int(average(g,'R','unique'))),
          pc(average(g,'R','first_online')),pc(average(g,'R','last_online')),pc(average(g,'R','fit_accuracy')),
          rate('hold',g) if g!='full' else rate('full')] for g in ['full']+shapes])
    add('训练首轮与末轮统计每步更新前的二选一准确率，打包后训练行对实际训练输入重新评分，重复行保留。前三个准确率列为两条规则的逐次判断均值，最后一列要求同题两次都对，不能直接作差。')
    add('- 新种子 11401–11412。12 套未见数字集合互不相同，但单个测试题可以跨种子重叠。每个种子两次完整适配、十次整类留出适配、十次打乱标签适配，加一套冻结底座预测。每次适配独立初始化，共用同一种子的起点与批次顺序。训练 4 轮，每轮 4 批，每批 12 个独立输入，共 192 个监督位置。')
    add('- 完整训练 48 行，按表的顺序，各类占 12、12、12、6、6 行。三位全等只有 6 个不同输入，每个用两次。拿掉一种结构后，由其它题型的同标签行补齐。两条真规则分别与自己的完整组匹配，所有监督位置的标签不变，每次 24 A 和 24 B。对完整组与真规则留出组，每个数字在每个位置、每个标签下均出现 4 次。')
    add('- 留出三位相同、仅前两位相同或仅首尾相同后，两条规则可用的题目集合相同，但为保证标签数一致，部分题目重复次数与位置会不同。留出仅末两位相同或三位全异时，两种形态互相补位。相对完整组，唯一输入数会减少。这些变化与题型缺失同时发生。')
    add('- 打乱标签组使用对应留出组的相同输入和频次。对每种可见结构内部把答案分成相等数量的 A 和 B，重复输入的标签保持一致。测试仍按两条目标规则评分。')
    add(f"- 冻结 Qwen2.5-7B-Instruct，112 个注意力投影模块，秩 32。使用 AdamW，学习率 0.0006，梯度裁剪 1.0，适配器增量范数上限 0.15，打包前 0.1455。INT8 打包、BF16 推理。RTX 3090 Ti 的 PyTorch 峰值分配 {max(float(z['peak']) for z in fits):.2f} GiB。模型输入是统一任务说明、当前三元组及箭头，答案只进入损失。移除适配器后底座分数与适配前一致。")
    add('- 运行第 4 个种子期间遇到 CUDA 错误，保留前三个完整种子，按原方案从第 4 个种子重新运行。未采用未完成的部分记录。完整运行日志和校验程序均在复现包中。')
    add('- 四种可见结构通常能排除另一条指定规则，但模型没有被告知只有两种候选规律。多个不同函数可能对训练集做出相同预测。结果只支持对这个任务、这个模型和监督式适配设置的判断，不能直接识别参数中的实现方式，也不能推及原版自监督 Hybrid CLS-v2。')
    add('复现包中的 transfer/shape_holdout/README.md 说明重算、试验数据和独立验证流程。')
    return '\n'.join(output).strip()+'\n'
if __name__=='__main__':print(build())
