from extra import *
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
work=Path.cwd()
report=(base/'report-base.md').read_text()
report+="""
## 4　只改变换行，保持答案索引相同

前四个种子的 32 条档在 4K 中答对 75/128，16K 中答对 127/128。看到这个异常后，对同四份 16K 文档做如下配对干预。所有排版删去换行后逐字一致，token 数均为 16384，各目标值的 token 位置逐一核对。各组均有 128 题。

| 排版或规则 | 完整原文 | CLS | 平均过滤比例 | 平均保留 token | 目标值仍在 | 请求回查 |
|---|---:|---:|---:|---:|---:|---:|
"""
for mode,label in [('original','原排版，记录独立成行'),('short','每句一行'),('flat','合并句末换行'),('unmasked','原排版，关闭结构噪声过滤'),('rescue','合并句末换行，关闭结构噪声过滤')]:
    g=[r for r in formats if r['style']==mode]
    assert len(g)==4
    report+=f"| {label} | {sum(r['full'] for r in g)} | {sum(r['cls'] for r in g)} | {st.mean(r['shed'] for r in g):.2%} | {st.mean(r['kept'] for r in g):.1f} | {sum(r['retained'] for r in g)} | {sum(r['flag'] for r in g)} |\n"
report+="""
**定位到一条具体实现规则。** 这版 [router.py](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/main/hybrid_cls_v2/router.py#L776-L780) 把至少 300 字符、空格和制表符占比低于 4% 的行标为疑似压缩代码，普通中文长行也会触发。背景很长、记录单独成行时，过滤恰好替系统筛掉了背景。剩余内容能放进 1536 token，代码直接保留所有非噪声 token，绕过了 24 段选取限制。将正文合成一个长段落后，记录也一起被丢掉。第一篇中库位 IJ 的答案应为 JR，模型却回了 IJ。缓存只留下 19 个提示 token。

这个错误还会绕过回查。过滤发生在候选片段被容量限制淘汰之前，检测不到被淘汰的目标，噪声占比高也不会自动要求回查。见 [hippocampus.py](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/main/hybrid_cls_v2/hippocampus.py#L352-L379) 和 [spill_boundary.py](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/main/hybrid_cls_v2/spill_boundary.py#L277-L288)。这里检验的是寄存器的回查标志。额外配置的上层路由可能采取其他策略。关闭结构噪声过滤的组保留原排版并复用对应的原文对照分数。关闭的函数还包含连续哈希行识别，合成材料没有这类行。

**重新审视 4K 容量。** 记录数量增加，背景单行长度也随之变短，两者在原生成器中存在混杂。下表在同一输入上移除结构过滤。24 条起逐篇验证了原始结构掩码全零，这些档位直接沿用原结果。

| 记录数 | 原过滤比例均值 | 默认 CLS | 关闭结构过滤 |
|---|---:|---:|---:|
"""
for n in [8,16,24,32,96]:
    g=[r for r in density if r['n']==n]
    assert len(g)==6
    report+=f"| {n} | {st.mean(r['shed'] for r in g):.1%} | {sum(r['cls'] for r in g)/(n*6):.1%} | {sum(r['unmasked'] for r in g)/(n*6):.1%} |\n"
report+="""
关闭结构过滤后，8 条和 16 条两档的正确总数均保持不变。故 4K 里观察到的 16 至 24 条之间的下降仍然存在。16K 原排版的结果则从 127 降至 85 题，这说明长文档的高分强烈依赖排版与过滤逻辑的配合。

## 5　六位数字与干扰项

换用四个新种子和三种中文表述。每篇 4K，32 个库位，每个库位另放一个容易混淆的盘点编号。要求生成完整六位提货编号并立即结束。128 题里，全文答对 119 题，CLS 答对 63 题，按“库位”和“提货”选整行答对 128 题。CLS 的 65 道错题中有 62 道目标值已经丢失，20 道输出了同库位的盘点编号。两类错误可以重叠。128 次查询均提示回查。更换答案长度、表述和干扰项是一次综合检验，无法据此区分它们的单独影响。

## 6　下一项决定性实验

1. **先检验过滤修复。** 在新的中文段落、代码和中英混排文档上做配对测试，比较原规则、停用规则、仅对明确代码块启用长行判断。首要指标是目标值被过滤且未请求回查的错误率，同时报告压缩率和总耗时。冻结配置后再用未参与改动的文档验收。
2. **区分检索和推理。** 参考 [RULER](https://arxiv.org/abs/2404.06654) 加入双跳关联与计数，再参照 [Lost in the Middle](https://arxiv.org/abs/2307.03172) 固定事实量、轮换证据位置。按相同活跃内存比较 CLS、近期窗口、词法检索和完整上下文。另设正确证据直接输入组，区分找不到证据与证据到手仍推理错误。
3. **测试长期更新。** 参考 [LongMemEval](https://arxiv.org/abs/2410.10813)，让同一事实跨轮更新并加入无答案问题。对过时答案、错误拒答、自信答错、实际回查次数和端到端延迟分别记账。以上三项是后续设计，本轮未运行这些公开基准。

## 范围与复现

本轮共 34 份主表文档与 1184 次双字母提问，另有独立的 4 份文档与 128 次六位数字提问。格式变体、重复验证和各对照组复用问题。结果只描述这一模型、实现版本、数据生成器和硬件组合。主方案先确定 8、32、96 三档，其余均为探索性扩展。按文档而非按问题重采样，样本较少，不能把重复提问视为独立证据。此前 128K 编号试验只验证了稀疏条件下的可运行性。此次对照覆盖 4K 和 16K，没有重做高密度 128K 或真实个人记忆任务。

复现包内的 STUDY.md 说明了命令和字段。data/summary 包含逐题回答、按篇统计、配对差及文档重采样区间。代码版本以包内快照和 SHA256SUMS 为准。
"""
report=report.replace('；','。')
(work/'cls7b-study.md').write_text(report)
files={p.name:p for p in (base/x for x in ['STUDY.md','protocol.md','analysis.py','extra.py','study.py','verify.py','heldout.py','format_probe.py','density.py','extend.py','run7b.py','manifest.json','LICENSE'])}
for d in ('hybrid_cls_v2','benchmarks'):
    for p in (base/d).glob('*.py'):files[str(p.relative_to(base))]=p
for p in list(src.glob('*.json'))+list(dest.glob('*.csv')):files['data/'+str(p.relative_to(src))]=p
files['cls7b-study.md']=work/'cls7b-study.md'
with ZipFile(work/'cls7b-study.zip','w',compression=ZIP_DEFLATED) as z:
    for name,p in sorted(files.items()):z.write(p,name)
    z.writestr('SHA256SUMS',''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+name+'\n' for name,p in sorted(files.items())))
print('PACKAGED',len(files))
