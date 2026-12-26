from score_rules import home, csvrows, shapes
from statistics import mean
def pc(x):return f'{float(x):.1f}%'
def pm(x):return f'{float(x):+.1f}'
def pr(x):return f'{float(x):.6f}'
def build():
    sc={(r['split'],r['source'],r['group'],r['metric']):r for r in csvrows('scores')}
    rows=[];fits=csvrows('fits');units=csvrows('clusters');tests=csvrows('contrasts')
    n=int(sc['far','R','macro','both']['n'])
    def v(g,m='both',src='R',split='far',key='mean'):return float(sc[split,src,g,m][key])
    def pct(*args):return pc(v(*args))
    def ci(*args):
        return f"{pct(*args)} [{v(*args,key='lo'):.1f}, {v(*args,key='hi'):.1f}]"
    def line(s):rows.append(s+'\n')
    def tab(t,rs):
        rows.append('| '+' | '.join(t)+' |')
        rows.append('|:---|'+'---:|'*(len(t)-1))
        for row in rs:
            assert len(row)==len(t)
            rows.append('| '+' | '.join(map(str,row))+' |')
        rows.append('')
    line('# Fast Weights 能随样例改变判定规则，并独立迁移吗？')
    line(f'Qwen2.5-7B-Instruct · 监督式 Fast Weights · {n} 个新种子 · {4*n} 次独立适配 · 无示例、无缓存测试')
    assert n==16 and all(float(t['difference'])>0 and float(t['holm_p'])<.05 for t in tests)
    line(f"**这套监督式快权重能利用样例改变位置判断，并把这种变化迁移到全新数字。** 撤掉示例后，比较前两位与比较首尾分别答对 {pct('macro','acc12')}、{pct('macro','acc13')}。要求同一道题在两套规则下都正确，按题型平衡后为 {ci('macro')}，打乱标签组为 {pct('macro','both','S')}。六项预设检验的 Holm 校正 p 值均小于 0.001。")
    line(f"**证据的边界。** 两条规则共用相等概念，输入的重复形态也都在训练中出现过。当前结果可以支持从示例中选择比较位置，无法判断模型是否从零学得了相等概念。若要求同一组数字的五种形态在两个规则下十次全对，通过率只有 {pct('blocks')}。")
    line('![两种规则及五种题型的表现](fw-rules.png)')
    line('## 1　把标签含义固定，改变要比较的位置')
    line('相等选 B，不等选 A。每个种子用同一组题做两次独立适配。一次只比较前两位（R12），一次只比较首尾（R13）。每次只给带正确答案的样例，不写规则名称，不解释位置含义。训练完成后只保留适配权重，所有测试题都单独输入。')
    line('同一题的两次评分很重要。7 7 2 的答案应从 B 变为 A，7 2 7 应从 A 变为 B。7 7 7 必须两次都选 B，7 2 2 和 7 2 5 必须两次都选 A。这样可以区分根据输入改判、忽略规则变化、把所有标签一起翻转。')
    line('**主指标。** 比较 A、B 两个词元的分数，平分取 A。同题双对要求同一个三元组分别加载两套适配权重后均答对。冲突题要改判，一致题要保持。下表按答案组合平衡计分，数值为跨种子平均，方括号为 95% 区间。')
    fields=[('macro','acc12','比较前两位'),('macro','acc13','比较首尾'),('conflict','both','冲突题双对'),('agree','both','一致题双对'),('macro','both','平衡后同题双对')]
    tab(['新数字题','正确监督','打乱标签','冻结底座'],[[lab]+[ci(g,m,src) for src in ['R','S','base']] for g,m,lab in fields])
    line(f"将前两位模型的答案直接用于首尾规则，同题双对为 {pct('macro','both','fixed12')}。把它逐题无条件翻转，双对为 {pct('macro','both','flip12')}。任何一律保持或一律翻转的策略，最多只能在一致题或冲突题这两类中的一类双对。按两类等权，理论上限为 50%。")
    line('## 2　五种题型暴露了哪些错误')
    lab={'xxx':'三位相同','xxy':'仅前两位相同','xyx':'仅首尾相同','xyy':'仅末两位相同','xyz':'三位全异'}
    examples=[('xxy','7 7 2','B / A',12),('xyx','7 2 7','A / B',12),('xxx','7 7 7','B / B',4),('xyy','7 2 2','A / A',12),('xyz','7 2 5','A / A',24)]
    tab(['题型举例','答案 12 / 13','每种子题数','前两位','首尾','同题双对 [95% 区间]','实际改判率'],
        [[q,ans,k,pct(g,'acc12'),pct(g,'acc13'),ci(g),pct(g,'change')] for g,q,ans,k in examples])
    line('实际改判率只问预测是否改变，改错也计入。题型举例说明相等关系，分数按每个种子的全部该类题计算。')
    line(f"在 {24*n} 组新数字冲突题上，{pct('conflict')} 两次都对，{pc(100-v('conflict','change'))} 没有改判，{pct('conflict','wrong_both')} 改了却两次都错。三项互斥。每个种子的两种冲突题各有 12 题，直接计数与等权得分一致。")
    weak=min(shapes,key=lambda g:v(g))
    line(f"双对率最低的题型是{lab[weak]}，为 {pct(weak)}。该题型的前两位规则准确率为 {pct(weak,'acc12')}，首尾规则为 {pct(weak,'acc13')}。这一排序只作描述，没有把最弱项与其他题型的差异单独做显著性检验。")
    line(f"**组合检查。** 对每组互不相同的有序数字 x、y、z，生成 xxx、xxy、xyx、xyy、xyz。五种形态乘两套规则，共十次判断必须全对。正确监督组通过率为 {ci('blocks')}，打乱标签组为 {pct('blocks','both','S')}。这项检查更严格，每个种子 24 组，组间共享题目，不能当作独立重复。")
    line('## 3　评分和泛化范围')
    line('首词元严格命中要求整个词表得分最高的词元就是正确标签。该指标会把先输出空格的回答判错，未测试后续生成。自然频率评分是按 64 道题直接平均，其中每条规则都只有 16 个 B，单猜 A 就能达到 75%。')
    tab(['正确监督组','比较前两位','比较首尾','同题双对'],
       [[name]+[pct(g,m) for m in ms] for name,g,ms in [
           ('主指标，平衡二选一','macro',['acc12','acc13','both']),
           ('平衡，全词表首词元','macro',['top12','top13','top_both']),
           ('自然频率，二选一','natural',['acc12','acc13','both']),
           ('自然频率，全词表首词元','natural',['top12','top13','top_both'])]])
    tops=[int(t['top']) for t in csvrows('trials') if t['split']=='far' and t['source']=='R']
    line(f"两套正确监督权重在全部新数字题上共作出 {len(tops):,} 次预测。首选词元为指定 A/B 的有 {sum(x in (362,425) for x in tops):,} 次，为单个空格（词元 220）的有 {tops.count(220):,} 次，另有 {tops.count(32)} 次是无前导空格的 A（词元 32），严格首词元评分不计作命中。该计数不做类型加权。")
    line('为区分原题记忆和迁移，下面在三个集合中仅比较冲突题。两种冲突形态等权，全部使用二选一评分。旧数字的三位全等题已全部用于训练，因此旧数字新组合没有三位全等项，不与远迁移题做整体平衡分数比较。')
    tab(['冲突题来源','每种子题数','比较前两位','比较首尾','同题双对','打乱后双对'],
        [[name,count]+[pct('conflict',m,'R',split) for m in ['acc12','acc13','both']]+[pct('conflict','both','S',split)]
          for split,name,count in [('seen','原题',24),('near','旧数字未见组合',36),('far','未见数字',24)]])
    line('## 4　六项事先设定的配对检验')
    line('差值为正确监督减对照，单位为百分点。每个种子内先汇总各条件，再整组配对比较。胜平负按种子统计。六项均正向且校正后 p < 0.05 才支持本任务中的关系切换与迁移。')
    names=['前两位 − 底座','前两位 − 打乱','首尾 − 底座','首尾 − 打乱','冲突双对 − 打乱','一致双对 − 打乱']
    tab(['比较','差值 [95% 区间]','胜 / 平 / 负','双侧 p','Holm p'],[[name,
      f"{pm(t['difference'])} [{pm(t['lo'])}, {pm(t['hi'])}]",f"{t['wins']} / {t['ties']} / {t['losses']}",pr(t['raw_p']),pr(t['holm_p'])] for name,t in zip(names,tests)])
    line('双侧配对符号翻转检验枚举所有 65,536 种组合。区间按种子有放回重采样 20,000 次，取 2.5% 与 97.5% 分位，不做多重校正。其余分析均为描述。16 个种子对应 15 套不同的留出数字集合，不同种子的测试题可能重叠，推断单位是随机划分、初始化及样本顺序构成的种子，不能外推到其它模型或所有任务。')
    line('### 各种子的配对表现')
    by={(int(z['seed']),z['group'],z['metric']):z['value'] for z in units if z['split']=='far' and z['source']=='R'}
    tab(['种子','前两位','首尾','冲突双对','一致双对','平衡双对','十次全对'],
         [[s]+[pc(by[s,g,m]) for g,m,_ in fields]+[pc(by[s,'blocks','both'])] for s in sorted({k[0] for k in by})])
    vals=[float(a) for (s0,g0,m0),a in by.items() if g0=='macro' and m0=='both']
    line(f"在 {sum(z>50 for z in vals)}/{n} 个种子中，平衡双对率超过了固定或全局反转策略的 50% 上限。最低值 {pc(min(vals))}，最高值 {pc(max(vals))}。")
    line('## 5　实验设计和适用范围')
    line('- 种子 10301–10316。每个种子随机抽 6 个训练数字，另 4 个留作测试。训练有 48 行、42 个不同输入。四种答案对各 12 行，其中三位全等只有 6 个不同输入，各用两次。每个位置上，每个数字在两类中出现次数相等。每条真实规则有 24 个 A、24 个 B，两规则之间有一半训练行需要改判。')
    line('- 在同一份输入上增加两次打乱答案训练。保持两套标签的联合计数，每种相等形态内让每条打乱规则的 A、B 各半，同一输入重复时标签一致。冻结底座不更新。所有训练组共用数据、初始化与批次顺序，执行顺序随机。')
    line('- 每次训练 4 轮、每轮 4 批、每批 12 行。输入任务说明固定为“Map each triple to A or B using one consistent rule.”，后接当前题和箭头，标签只进入损失。每题为单独的批次行，无跨题注意力。每个独立适配回合内规则固定，在回合之间切换，未测试在一套持续更新的权重上先学后改。')
    line('- 主测试将每个种子全部 4³ 个三元组穷举一遍。答案对 BB、BA、AB、AA 各占 1/4 权重，AA 内末两位相同和三位全异各占一半。冲突指标平分 BA 和 AB，一致指标平分 BB 和 AA。36 次旧数字新组合冲突判断涵盖两种形态各 18 题。')
    line(f"- 冻结 Qwen2.5-7B-Instruct。112 个注意力投影模块，秩 32，AdamW 学习率 0.0006，梯度裁剪 1.0，增量范数上限 0.15，打包前 0.1455。INT8 打包，BF16 推理，RTX 3090 Ti 上 PyTorch 峰值 {max(float(t['peak']) for t in fits):.2f} GiB。每次独立加载适配器，模型调用均关闭缓存。首批初始分数一致，移除适配器后底座分数不变。")
    line('- 本轮是监督式 Fast Weights 改造版。实验只在两个位置关系之间改变监督。即便两套规则均可迁移，行为数据仍无法证明相等概念本身是从零学得，或排除模型识别有限重复形态后套用标签。结果也不能替代原版自监督目标的评测。')
    line('完整的本地预设方案、逐题分数与复核方法见复现包内 transfer/rule_switch/README.md。')
    return '\n'.join(rows).strip()+'\n'
if __name__=='__main__':print(build())
