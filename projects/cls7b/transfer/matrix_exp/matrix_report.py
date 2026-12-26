"""Construct all numerical tables from CSV. Interpretations are written after the last run."""
import json,statistics
from verify import root,table
from design import K,P
def pc(v):return f'{float(v):.1f}%'
def interval(r,m):return f'{pc(r[m])} [{float(r[m+"_lo"]):.1f}, {float(r[m+"_hi"]):.1f}]'
def diff(r,extra=False):
    v,lo,hi=('diff','lo','hi') if extra else ('difference','low','high')
    return f'{float(r[v]):+.1f} [{float(r[lo]):+.1f}, {float(r[hi]):+.1f}]'
def results():
    r={(x['train'],x['test']):x for x in table('scores')}
    a={(x['train_min'],x['test']):x for x in table('columns')}
    e={(x['contrast']):x for x in table('contrasts') if x['metric']=='ab'}
    h={(x['subset'],x['contrast']):x for x in table('extra')}
    return r,a,e,h
def build():
    r,a,e,h=results()
    log=table('fits')
    out=[]
    def line(text):out.append(text+'\n')
    def tab(headers,rows):
        out.append('| '+' | '.join(headers)+' |')
        out.append('|:---|'+'---:|'*(len(headers)-1))
        for row in rows:
            assert len(row)==len(headers)
            out.append('| '+' | '.join(map(str,row))+' |')
        out.append('')
    def cell(i,j,m='ab'):return pc(r[str(i),str(j)][m])
    def avg(j,m='ab',start=1):return pc(a[str(start),str(j)][m])
    def test(label,t,extra=False):
        return [label,pc(t['left']),pc(t['right']),diff(t,extra),f"{t['win']} / {t['tie']} / {t['lose']}",f"{float(t['raw_p']):.4f}" if t['raw_p'] else '—',f"{float(t['holm_p']):.4f}" if t['holm_p'] else '—']
    line('# Fast Weights 学到的规则，换个上下文还能用吗？')
    line('Qwen2.5-7B-Instruct　·　监督适配　·　首尾相等判断　·　10 个新种子　·　120 次训练')
    line(f"**两条无答案例题就能恢复大部分二选一表现，精确匹配训练条数还有额外收益。** 训练时见过示例的五组，测试不带示例时平均 {avg(0)}，给一条 {avg(1)}，给两条 {avg(2)}。与六道例题等长的普通英文仅得 {avg('text')}。六道题保留格式、把问号换成下划线后，平均仍有 {avg('blank')}。")
    line(f"**输出方式会改变结论。** 给 11 条问号示例时，A/B 二选一为 {avg(11)}，全词表首词元命中只有 {avg(11,'exact')}，有 {avg(11,'question')} 的首选词元是问号。如果部署时既无示例又不限制输出，本轮最可靠的配置是训练时也隔离示例，全词表首词元命中 {cell(0,0,'exact')}。")
    line('![两种评分下的训练与测试交叉矩阵](fw-matrix.png)')
    line('## 1　如何读这两张图')
    line('每一行固定训练时可以看到的无答案例题数，每一列固定测试时给出的无答案例题数。沿同一行移动时，适配器参数保持完全相同。数字 0 表示有任务说明和当前题，没有例题。例题只展示问题，答案位置统一是问号。')
    line('例如看到三元组 4 2 4 时，两套映射分别要求选择 B 和 A。测试时不会告诉模型应该使用哪套映射。对同一个种子，两套映射的题目及测试提示完全相同，唯一区别是经过相反监督得到的 Fast Weights。未加载适配器的底座在两套映射上的二选一平均正确率按设计必为 50%。')
    line('**A/B 二选一准确率**　每题只比较 A、B 两个候选词元的分数，同分取 A。')
    for key in ['ab','exact']:
        if key=='exact':
            line('**全词表首词元准确率**　正确标签必须是所有词元中得分最高的一个。问号、空白等都算错。该指标只检查首词元，没有评估多词元回答。')
        tab(['训练 / 测试']+[str(j)+' 条' for j in K],[[str(i)+' 条']+[cell(i,j,key) for j in K] for i in K])
    line('## 2　预设主检验')
    line('差值按左项减右项计算，单位为百分点。胜、平、负以种子为单位。比较均使用 A/B 二选一，先在种子内对两个标签方向及提示题库求平均，再对指定训练组等权平均。')
    hdr=['左项 − 右项','左项','右项','差值 [95% 区间]','胜 / 平 / 负','原始 p','Holm p']
    tab(hdr,[test(label,e[key]) for key,label in [
        ('recover','训练 ≥1，匹配 − 无示例'),('one','训练 ≥2，给 1 条 − 无示例'),
        ('match_vs_one','训练 ≥2，匹配 − 给 1 条'),('diagonal','正条数区，匹配 − 错配'),
        ('isolation','均测零条，训练 0 − 训练 ≥1')]])
    line('“匹配”指测试时和训练时的可见条数相同。“正条数区”只取训练和测试均有示例的 5×5 子矩阵，比较 5 个对角格和 20 个非对角格。两边每个训练长度、每个测试长度权重都一样，因此单纯行效应或列效应不会产生这个差值。差值为正仍可能由个别长度带动。')
    line(f"**多数恢复发生在最初两条，匹配收益因组而异。** 训练 6 条时，测试给 2 条已达到 {cell(6,2)}，给 6 条为 {cell(6,6)}。训练 11 条时，给 2 条为 {cell(11,2)}，给 11 条为 {cell(11,11)}。训练 1 条时，给 1 条为 {cell(1,1)}，给 11 条反而为 {cell(1,11)}。因此两条可以作为这组任务的起始选择，不能视作适用于所有训练长度的临界点。")
    line(f"**无示例使用需要单独考察。** 训练零条、测试零条时，二选一为 {cell(0,0)}，对这个训练组在测试时追加六道问号例题会降到 {cell(0,6)}。模型在训练和推理之间切换提示条件时，变化可以朝两个方向发生。")
    line('## 3　提示内容与实际输出')
    line('![不同条数与等长内容的交叉对照](fw-matrix-controls.png)')
    line('以下各行都对训练时见过 1、2、3、6、11 条例题的五组等权平均。六条问号题、下划线题、英文各有 120 个前缀词元。下划线在每道例题中只替换一个词元，其余内容不变。英文为结构相近的六句图书馆花园描述。')
    tab(['测试提示','A/B [95% 区间]','全词表命中','首选 A/B','首选 ?','首选 _','双向命中','AUC'],
        [[name,interval(a['1',str(j)],'ab')]+[avg(j,m) for m in ['exact','valid','question','blank','both','auc']]
         for j,name in [(0,'无示例')]+[(n,f'{n} 条问号题') for n in P]+[('blank','6 条下划线题'),('text','6 句普通英文')]])
    line('双向命中要求同题在两套相反映射中都选对。问号和下划线统计包括带空白、换行的变体。AUC 使用 B 减 A 的分数做排序，在两种映射中分别计算。AUC 高说明分数能区分两类题，但分数与零比较时仍可能选错标签。')
    line(f"**填满同样的长度不足以解释恢复。** 六道下划线题比等长英文高 {float(e['blank_vs_text']['difference']):.1f} 个百分点。两种提示没有展示正确标签，但任务说明、三元组和答案位的结构等细节都不同。问号换成下划线时，模型更常把下划线排在第一，说明模仿占位符会影响实际输出。")
    line(f"**读取依赖有直接的行为证据。** 无示例时，能在两套相反映射下都选对的题对占 {avg(0,'both')}。加回两条无答案题后上升到 {avg(2,'both')}。提示本身无法告诉模型本次该把相等映射到 A 还是 B，区分方向的信息来自本次适配。这说明单看撤掉示例后的低分，会低估适配器保留的信息。")
    line('## 4　查看前两个种子后追加的检验')
    line('最初两个种子出现了从一条到两条的提升。为避免用发现这个现象的数据验证自己，下面只用当时尚未查看得分的另外八个种子 9203–9210。追加方案独立记录，六项比较在组内做 Holm 校正。这是同一批实验的内部验证，仍需独立复现。')
    tab(hdr,[test(label,h['held_out',key],True) for key,label in [
        ('two_vs_one','训练 ≥2，给 2 条 − 给 1 条'),('match_vs_two','训练 ≥3，匹配 − 给 2 条'),
        ('interior','2、3、6、11 区，匹配 − 错配'),('blank_vs_text','下划线 − 等长英文'),
        ('qm_vs_blank','问号 − 等长下划线'),('exact_11_vs_1','全词表，给 11 条 − 给 1 条')]])
    line('前五行是二选一，最后一行是全词表首词元命中。后三行均对五个非零训练组取平均。后八个种子的最小可取双侧 p 值为 0.0078125。区间不含零而校正后未显著的情形可能出现。')
    line('后八个种子全部支持从一条增至两条的收益，也全部支持去掉一条组后的匹配优势。训练至少三条时，精确匹配与只给两条的差异在多重校正后没有达到 0.05。两条是否足以替代精确匹配，仍需指定允许损失的幅度并做等效性或非劣效检验。')
    line('## 5　稳健性和训练检查')
    line('下表比较同一训练组面对两套不重叠的匹配例题时的二选一表现。最后两列分别对两套相反映射单独评分。零条组没有题库差异。')
    tab(['训练条数','测 0 条 [95% 区间]','匹配 [95% 区间]','题库 1','题库 2','相等选 B','相等选 A'],
        [[i,interval(r[str(i),'0'],'ab'),interval(x,'ab')]+[pc(x['ab_bank'+b]) if i else '—' for b in ['0','1']]+[pc(x[f]) for f in ['equal_B','equal_A']] for i in K for x in [r[str(i),str(i)]]])
    def mn(k,m):return statistics.mean(float(row[m]) for row in log if int(row['train'])==k)
    tab(['训练条数','首轮在线','末轮在线','末轮损失','平均模块范数','试改可见示例的最大分差均值'],
        [[i,pc(mn(i,'first_online')),pc(mn(i,'last_online')),f"{mn(i,'last_loss'):.4f}",f"{mn(i,'norm'):.4f}",f"{mn(i,'probe'):.3f}"] for i in K])
    line('在线准确率按各步更新前的预测计。每次训练首批都通过了可见性检查。改动待答标签及不可见示例，预测分数保持一致。把可见答案位的问号换成 A 后，非零组分数发生变化。掩码还检查了跨层间接路径。每组移除适配器后，无示例底座预测与训练前一致。')
    line('## 6　复现方法与结论边界')
    line('- 9201–9210 共 10 个新种子，每个种子用 6 个数字生成 48 道类别平衡题。测试 16 题的三个位置均取自另外 4 个数字。各位置数字频次在两类间平衡。训练 6 种长度，每种用两种反向标签独立训练。每个种子共用数据、初始化、批次与题库，训练组执行顺序随机。')
    line('- 每步打包 11 条无答案例题和 12 个目标，均为 20 词元。只允许目标读取末尾 k 道例题以及自身的前文，目标间相互隔离。例题取同一轮另一批，不含该批目标题。每轮 4 批，训练 4 轮，每次训练 7,360 个物理输入词元，192 个正确监督位置。只有目标标签参与二选一交叉熵。')
    line('- 测试时从训练集抽取两套互不重叠的 11 道例题作为无标签提示，按长度取后缀，保留距目标题最近的示例。每个条件重建上下文。零条每格 320 次判断，其余主矩阵每格 640 次，题目和权重多次复用。统计样本量是 10 个种子，不能按预测次数计算显著性。')
    line(f"- 冻结 Qwen2.5-7B-Instruct。112 个注意力投影模块，秩 32。AdamW 学习率 0.0006，梯度裁剪 1.0，模块范数上限 0.15，打包前降到 0.1455。INT8 打包、BF16 推理。本机 RTX 3090 Ti 上 PyTorch 峰值分配 {max(float(r['peak']) for r in log):.2f} GiB。")
    line('- 双侧配对符号翻转检验枚举所有种子符号组合，主检验与后续留出检验分别用 Holm 校正，阈值为 0.05。区间按种子整组有放回重采样 20,000 次，取 2.5% 和 97.5% 分位，均为逐项区间。表内差值按未舍入均值计算。')
    line('- 例题数量同时改变输入长度、内容和注意力分布。等长实验只比较三种具体提示，不能把某个词元或格式独立认定为唯一原因。测试只覆盖六个离散长度。二选一结果体现对标签方向的利用，不能直接定位参数中的存储机制，也不能证明模型从零发明了首尾相等这一概念。')
    line('- 结论限于本合成任务和监督式 Fast Weights 改造。原版 Hybrid CLS-v2 的训练目标不同。复现包的 transfer/matrix_exp/README.md 说明原始预测、评分、重训与校验方式。')
    return '\n'.join(out).strip()+'\n'
if __name__=='__main__':print(build())
