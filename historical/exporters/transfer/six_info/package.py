raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from analysis import *
from verify import audit
from probes import probe
import zipfile,tempfile,subprocess,shutil,importlib.metadata as md
names={'A':'A 全部正确','B':'B 只留一个答案','C':'C 遮住全部答案','D':'D 随机标签','E':'E 中间数字奇偶','F':'F 完全隔离'}
def build(final=True):
    scores,effects,switches,mat,docs=run(final)
    diag=probe(mat,docs)
    r={(v['arm'],v['split']):v for v in scores}
    e={v['contrast']:v for v in effects}
    n=r['A','far']['n'];num=16*n
    rows=[]
    line=rows.append
    def pc(x):return f'{x:.1f}%'
    def ci(a):
        x=r[a,'far']
        return f"{pc(x['accuracy'])} [{x['accuracy_lo']:.1f}, {x['accuracy_hi']:.1f}]"
    def ppt(k):
        t=e[k] if type(k)==str else k
        return f"{t['estimate']:+.1f} [{t['lo']:+.1f}, {t['hi']:+.1f}]"
    def acc(a,g='far'):return pc(r[a,g]['accuracy'])
    def tab(keys,records):
        line('| '+' | '.join(keys)+' |')
        line('|:---|'+'---:|'*(len(keys)-1))
        for row in records:line('| '+' | '.join(map(str,row))+' |')
        line('')
    line('# 六条示例里有多少正确答案，会改变 Fast Weights 的迁移吗？\n')
    line('Qwen2.5-7B-Instruct　·　BF16　·　16 步监督适配　·　10 个新种子　·　首尾相等判断\n')
    line(f"**撤掉例题后，完全隔离组表现最好。** 完全隔离时准确率为 {acc('F')}，保留六道题、仅用问号遮住答案时为 {acc('C')}。配对差为 {ppt('F-C')} 个百分点，Holm 校正后 p = {e['F-C']['holm']:.4f}。这两组都不能从提示读到正确标签，区别在于训练时能否读取六道题及其格式。\n")
    line(f"**正确标签不是唯一因素。** 固定六条可见，把全部正确答案换成问号后，撤掉例题的成绩变化为 {ppt('C-A')} 个百分点。恢复六道无答案的题，C 组的二选一成绩又回到 {acc('C','matched')}。这表明适配器保留了标签方向，读取它可能依赖特定输入。\n")
    line(f"**标签内容影响模型如何使用提示。** 把相同六道查询例题的正确标签反转，A 组从 {acc('A','good')} 降到 {acc('A','bad')}，D 组从 {acc('D','good')} 变为 {acc('D','bad')}。在本任务中，若上线后不保留示例，训练时完全隔离最可靠。仅遮住答案仍保留了大量上下文，不能替代隔离。\n")
    line('![撤掉示例与反向提示的配对对照](fw-six.png)\n')
    line('## 一　六组只改了什么\n')
    line('每次训练都输入六道例题，再放入十二道待答题。A–E 组的例题文本相同，只换答案处的单个词元。每道待答题能看到六条例题，看不到其余待答题。F 组在相同位置放入六道正确例题，掩码阻断全部读取。所有组都对十二道目标题给正确监督，只对目标答案计算交叉熵。\n')
    tab(['组别','六条例题的标签','控制的因素'],[
        [names['A'],'6 个正确标签','可从前文读取目标映射'],
        [names['B'],'1 个正确，5 个问号','一次提示是否足够，每步轮换位置'],
        [names['C'],'6 个问号','保留题目格式，去掉目标标签'],
        [names['D'],'独立等概率抽 A/B，每次呈现重抽','保留标签外观，打破稳定规则'],
        [names['E'],'中间数字的奇偶，按种子切换方向','另一条稳定规则，和目标无关'],
        [names['F'],'6 条全遮挡','物理长度不变，实际可见条数为零']])
    line('每个种子分别训练“首尾相等选 B”和“首尾相等选 A”两套相反映射。D 和 E 在两次训练中给出完全相同的提示。E 的奇偶标签在完整训练集两个真类中的频次相等。D 在单批可能碰巧与目标一致。问号在 A、B 标签位置占用相同的一个词元。\n')
    line('## 二　主检验 · 撤掉整段提示，测试新数字\n')
    line('训练只在六个数字上进行，每道远迁移题的三个位置都取自另外四个数字。保留统一说明和当前题，不提供例题或例题 KV。主评分在 A/B 两个词元间取较大分，平分选 A。每组共 320 次判定，按 10 个种子配对。双向命中要求同一道题在两套相反的标签映射下都答对。全词表要求目标标签为所有词元的第一名，AUC 分别按两套映射的 B 减 A 得分排序。\n')
    tab(['训练组','原题','旧数字新组合','新数字 [95% 区间]','双向命中','全词表','AUC'],[
        [names[a],acc(a,'seen'),acc(a,'near'),ci(a),str(r[a,'far']['both'])+f'/{num}',pc(r[a,'far']['exact']),pc(r[a,'far']['auc'])] for a in arms])
    line('### 预设的五项配对对比\n')
    line('取左侧组减右侧组，正值代表左侧准确率较高。胜平负按整个种子计算。每个对比枚举 2¹⁰ 种符号组合，双侧检验，Holm 校正五个 p 值，显著性阈值 0.05。方括号是按种子整组重采样 20,000 次的 95% 百分位区间，没有多重校正，可能与校正后的精确检验不同。\n')
    labels=['遮住全部 − 全对','遮住全部 − 只留一个','完全隔离 − 遮住全部','随机 − 全对','奇偶 − 全对']
    tab(['比较','含义','差值与区间（百分点）','胜 / 平 / 负','原始 p','Holm p'],[[x['contrast'],lab,ppt(x),f"{x['wins']} / {x['ties']} / {x['losses']}",f"{x['p']:.4f}",f"{x['holm']:.4f}"] for x,lab in zip(effects[:5],labels)])
    line(f"作为描述，完全隔离相对全部正确的差值为 {ppt('F-A')} 个百分点。只留一个相对六个全对的差值为 {ppt('B-A')} 个百分点。没有显著差异不能当成等效证明。\n")
    line('## 三　同一套权重如何使用提示\n')
    line('在相同新数字题上，查询时恢复一组符合训练格式的六条例题，或对所有组统一给正确或完全相反的标签。每次只改输入，不再次学习。评分一直按训练映射。底座参照使用相同的匹配提示，但无适配器。F 的匹配条件为无提示。\n')
    tab(['组别','无示例','匹配训练格式','匹配提示仅底座','给六条正确','给六条相反','正确减相反（百分点）'],[[names[a],acc(a),acc(a,'matched'),acc(a,'frozen'),acc(a,'good'),acc(a,'bad'),ppt(a+' good-bad')] for a in arms])
    line(f"在 C 组，恢复六道不带答案的例题后，相对去除整段例题变化 {format(diag[2]['bare_gain'],'+.1f')} 个百分点，配对区间 [{diag[2]['bare_gain_lo']:+.1f}, {diag[2]['bare_gain_hi']:+.1f}]。这六个问号没有指明本轮标签方向。底座在两种相反映射下看到的文本相同，因而配对均分必为 50%。\n")
    line(f"将 C 组同一测试题在两种反向映射下成对检查，不带示例时 {r['C','far']['both']}/{num} 对都正确，恢复六道问号题后 {r['C','matched']['both']}/{num} 对都正确。对同一题，两种映射的问号提示完全一样，能随训练方向变化的信息只能来自载入的适配器。仅由撤掉示例后的低分无法断言权重没有学到本轮映射。\n")
    with (home/'top_tokens.csv').open(encoding='utf-8-sig') as stream:
        q={x['arm']:x for x in csv.DictReader(stream) if x['split']=='matched'}
    line('### 问号是否被模型当成了要续写的答案？\n')
    line('下面均为与训练匹配的提示。二选一只比较 A 和 B。全词表统计最高分的第一个词元，不计之后的多轮输出。问号统计包含带换行的问号词元。该检查在发现两种评分差距后增加。\n')
    tab(['组别','A/B 二选一','全词表正确','首选 A 或 B','首选问号'],[[names[a],acc(a,'matched'),pc(r[a,'matched']['exact']),pc(r[a,'matched']['valid']),str(int(q[a]['question'])+int(q[a]['question_newline']))+'/'+q[a]['n']] for a in arms])
    line('问号提示下的高二选一成绩说明正确标签往往排在另一个标签前面。若直接贪心生成，模型可能先输出问号，不能把这个成绩当成自由生成准确率。\n')
    line('### 四种组合的逐题核对（补充分析）\n')
    line('针对同一输入，同时切换训练时使用的映射和查询时提示的映射，得到四种组合。下表将每个题对分到互斥类别。仅在四次都满足时才归为跟随权重或跟随提示。始终输出同一标签单列，其余包括只在部分组合上改变答案的情形。该统计是在观察前两个种子后增加的，不作为主检验。\n')
    tab(['组别','始终跟随训练映射','始终跟随提示','固定输出','其他'],[[names[d['arm']]]+[str(d[key])+f'/{num}' for key in ['weights','context','fixed','other']] for d in diag])
    line('## 四　过程记录和边界\n')
    tab(['组别','相等选 B','相等选 A','首轮在线','末轮在线','末轮损失','平均模块范数'],[[names[a],pc(x['trueB']),pc(x['trueA']),pc(x['first_acc']),pc(x['last_acc']),f"{x['last_loss']:.4f}",f"{x['norm']:.4f}"] for a in arms for x in [r[a,'far']]])
    line('前两列是撤掉提示后，在两种标签映射下的全新数字准确率。在线正确率按训练时每步更新前的预测计算。范数为打包前每个投影模块的有效增量 Frobenius 范数，跨轮和模块平均。\n')
    line('- 新种子 8201–8210，每个种子生成 48 道类别平衡的训练题，首、中、尾三个位置分别在正负类中的数字频次相等。每轮 4 批，题目无放回洗牌。支持例题取同轮另一批的六行，与该批目标无交集。每批 18 行，每行 20 token，16 步合计 5,760 个物理输入 token 和 192 个监督位置。')
    line('- 六组共用同一组底座、数据、批次顺序、标签方向、初始化和优化器，组别执行顺序随机。冻结 Qwen2.5-7B-Instruct，秩 32，112 个注意力投影模块，随机 A 矩阵、零 B 矩阵初始化。AdamW 学习率 0.0006，梯度裁剪 1.0，模块范数上限 0.15，打包前 0.1455。INT8 存储，BF16 推理。')
    line(f"- 每种条件和标签方向都对首批进行掩码检查。改变待答题的答案不会改变任何待答位置的分数。改变例题标签时 A–E 组有响应，F 组不变。每组训练前后，移除适配器的底座预测一致。RTX 3090 Ti 的 PyTorch 峰值分配 {max(d['peak'] for d in docs):.2f} GiB。")
    line('- 一条正确例题可能已经足以暴露本轮二元映射，不能把正确例题数等同于独立信息比特。C 的问号可能成为输入格式提示。D 和 E 是两种干扰条件，没有告知模型规则已改变。F 与 C 的比较包含能否读到题目、格式、相对位置关系和梯度路径等变化，不能单独估计可见长度的纯效应。')
    line('- 观察值反映标签决策和提示依赖，不能直接测出参数存储容量。任务是合成三元组，结论限于这套训练与查询条件。原版 CLS 使用不同的自监督训练目标，本轮不能代替对原版的评测。\n')
    line('方案、原始读数、提示干预记录和重算脚本见复现包内 transfer/six_info/README.md。')
    return '\n'.join(rows)+'\n'
def main():
    content=build()
    audit()
    from figure import render
    render(home/'fw-six.png')
    files={'fw-six.png':(home/'fw-six.png').read_bytes()}
    for folder,pattern in [(home,'*.py'),(home,'*.md'),(home,'*.sha256'),(home,'*.txt'),(home,'*.csv'),(home,'cases.json'),(home/'data','*.json'),(home.parent,'dataset.py'),(home.parent,'run.py'),(home.parents[1],'run7b.py'),(home.parents[1],'LICENSE'),(home.parents[1],'manifest.json'),(home.parents[1]/'hybrid_cls_v2','*.py'),(home.parents[1]/'benchmarks','reproduce_o1_kvcache.py')]:
        for p in folder.glob(pattern):files[str(p.relative_to(home.parents[1]))]=p.read_bytes()
    files['fw-six.md']=content.encode()
    files['versions.txt']=('\n'.join(k+'=='+md.version(k) for k in ['numpy','transformers','tokenizers','torch','safetensors','matplotlib','pillow'])+'\n'+sys.version).encode()
    for name in ['fw-six']:
        path=home.parents[3]/'logs'/name
        d=path/(path/'latest').read_text().strip()
        assert (d/'exit.code').read_text().strip()=='0'
        files['logs/'+name+'.txt']=(d/'output.log').read_text().replace(str(Path.home()),'~').encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);path=root/'fw-six.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():z.writestr(k,v)
        with zipfile.ZipFile(path) as z:
            assert z.testzip()==None
            z.extractall(root)
        subprocess.run([sys.executable,'analysis.py','--final'],cwd=root/'transfer/six_info',check=True)
        subprocess.run([sys.executable,'verify.py'],cwd=root/'transfer/six_info',check=True)
        subprocess.run([sys.executable,'probes.py','--final'],cwd=root/'transfer/six_info',check=True,stdout=subprocess.DEVNULL)
        for k,v in files.items():assert (root/k).read_bytes()==v,k
        shutil.copyfile(path,Path.cwd()/path.name)
        (Path.cwd()/'fw-six.md').write_text(content)
        shutil.copyfile(home/'fw-six.png',Path.cwd()/'fw-six.png')
        print('OK',len(files))
if __name__=='__main__':main()
