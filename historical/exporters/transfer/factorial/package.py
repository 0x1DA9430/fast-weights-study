raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from analysis import *
import zipfile,tempfile,subprocess,shutil,importlib.metadata as md
def build():
    scores,effects=run(True)
    rows=[]
    def line(s=''):rows.append(s)
    def tbl(header,items):
        line('| '+' | '.join(header)+' |')
        line('|:---|'+'---:|'*(len(header)-1))
        for item in items:line('| '+' | '.join(map(str,item))+' |')
        line()
    def pc(v):return f'{v:.1f}%'
    def ci(r):return f"{r['acc']:.1f}% [{r['lo']:.1f}, {r['hi']:.1f}]"
    line('# 快权重学不会规则，换损失还是松开权重限制？\n')
    line('Qwen2.5-7B-Instruct · BF16 · Hybrid CLS-v2 · RTX 3090 Ti · 8 个新种子 · 192 次拟合\n')
    line((home/'findings.md').read_text())
    line('## 两个开关\n')
    tbl(['组别','损失','有效权重增量限制'],[['A','序列预测','开'],['B','序列预测','关'],['C','答案分类','开'],['D','答案分类','关']])
    line('每次使用 48 个正负平衡的三元组。每个任务按种子 5201–5208 重新划分数字，6 个训练、4 个留出。每次拟合后测 16 道原题、16 道旧数字新组合、16 道全新数字题。每个种子把 A/B 标签完全互换再独立拟合，包含题目顺序在内的其他输入不变。大小题排除相等，近迁移还排除训练中的无序首尾对。相等题每一列的数字频率在两类相等。每次只加载临时权重，查询不给示例或 KV。\n')
    line('原模型冻结。每组使用相同的 112 个投影模块、秩 32、AdamW、梯度裁剪 1.0、INT8 打包及 BF16 读出。限制针对每个模块有效增量的 Frobenius 范数，每步上限 0.15，打包前收紧到 0.1455。关闭时取消这两处投影，梯度裁剪照旧。分类损失只在正确标签处计算 A/B 两类交叉熵。这同时改变预测位置和候选词集合。\n')
    line('**主实验**沿用原版在线训练。每轮文档 396 token，256 token 分块，两块各更新一次。原版超网络初始化和路由相同。A 按原版加权预测后续词元，记录动态学习率并给 B、C、D 逐步重放。C、D 仍然看到同一长串示例。A 直接调用原项目的 prefill，仅记录优化器实际学习率及打包前范数，不采集该组损失。\n')
    line('**探索性复核**使用同一批相等题，改为每行独立输入，随机 A 矩阵、零 B 矩阵初始化。每批 12 条，4 轮共 16 步，固定学习率 0.0006。组内每批顺序一致。A/B 对独立行含答案做普通下一词元预测，C/D 只用答案分类。这里还改变了训练样本的上下文、初始化和学习率，不能用跨实验差异估计步数的单独效果。\n')
    line('## 成绩与训练记录\n')
    line('主指标是新数字上的 A/B 二选一准确率，平分选 A。每格共 256 次判定，按种子配对，以 20,000 次整组 bootstrap 计算 95% 百分位区间。各题并不独立。双向命中要求同一道题在反转标签前后均正确。全词表列要求正确标签在所有 token 中排第一。AUC 按各轮 B 减 A 分数计算后平均，平分记半。\n')
    for m,t,title in [('original','match','原版两步 · 首尾相等'),('original','order','原版两步 · 首位大于末位'),('independent','match','独立行 16 步 · 首尾相等')]:
        line('### '+title+'\n')
        r={(x['arm'],x['split']):x for x in scores if x['mode']==m and x['task']==t}
        tbl(['组别','原题','新组合','新数字 [95% 区间]','双向命中','全词表','AUC'],[[a,pc(r[a,'seen']['acc']),pc(r[a,'near']['acc']),ci(k),str(k['both'])+'/128',pc(k['exact']),pc(k['auc'])] for a in 'ABCD' for k in [r[a,'far']]])
        tbl(['组别','打包前平均范数','每轮平均裁剪次数','新题选 A','平均正确标签分差'],[[a,f"{k['norm']:.4f}",f"{k['clamps']:.1f}",pc(k['pctA']),f"{k['margin']:+.3f}"] for a in 'ABCD' for k in [r[a,'far']]])
        names={'objective':'换成答案分类','release':'松开限制','interaction':'交互','B-A':'仅松开限制 B−A','C-A':'仅换目标 C−A','D-C':'分类后松开 D−C','D-B':'松开后换目标 D−B'}
        tbl(['配对对比','差值（百分点）','95% 区间','胜 / 平 / 负','Holm p'],[[names[k['factor']],f"{k['estimate']:+.2f}",f"[{k['lo']:+.2f}, {k['hi']:+.2f}]",f"{k['wins']} / {k['ties']} / {8-k['wins']-k['ties']}",str(k['holm']) or '—'] for k in effects if k['mode']==m and k['task']==t])
    line('## 怎样读这些数字\n')
    line('目标主效应为 ((C−A)+(D−B))/2，解除限制主效应为 ((B−A)+(D−C))/2，交互为 (D−C)−(B−A)。胜平负按种子的差值符号计。预设主实验共六项双侧精确符号翻转检验，Holm 校正。其余对比为描述性结果。区间未校正多重比较。所有种子结果都相同时区间会退化为一点，不能当成总体无差异的证明。\n')
    line('原版每个模块可以被多次裁剪，表中统计总事件数。平均范数先按 112 个模块平均，再按轮平均。取消上限只改变临时权重，不能据此判断底座其他能力有无损失。两个任务测的是已知关系与新标签的结合，无法证明模型从零发明了算法。大小题可被首位阈值等捷径部分解决。\n')
    line('**运行记录。** 首次启动时，完整文本中两处说明性 A/B 被误计入标签，48 个答案的断言阻止了写入。修正为仅选择箭头后的 A/B 后重新运行，所有批次通过。独立行分支直接取标签，不受影响。另一次预检中，插桩版与另一次原版训练所得权重未通过逐位相等断言，原因未确定。该次未写入样本。正式 A 组改为直接调用原实现，不能保证 GPU 重训逐位一致。两次中止的日志、脚本与校验记录都在复现包中。')
    return '\n'.join(rows)+'\n'
def main():
    content=build()
    files={}
    for folder,pattern in [(home,'*.py'),(home,'*.md'),(home,'*.sha256'),(home,'*.txt'),(home,'*.csv'),(home,'cases.json'),(home/'data','*.json'),(home.parent,'dataset.py'),(home.parent,'run.py'),(home.parents[1],'run7b.py'),(home.parents[1],'LICENSE'),(home.parents[1],'manifest.json'),(home.parents[1]/'hybrid_cls_v2','*.py'),(home.parents[1]/'benchmarks','reproduce_o1_kvcache.py')]:
        for p in folder.glob(pattern):files[str(p.relative_to(home.parents[1]))]=p.read_bytes()
    files['report.md']=content.encode()
    files['versions.txt']=('\n'.join(k+'=='+md.version(k) for k in ['numpy','transformers','tokenizers','torch','safetensors'])+'\n'+sys.version).encode()
    for name in ['ablate-main','ablate-ind','ablate-ref','ablate-stock']:
        path=home.parents[3]/'logs'/name
        d=path/(path/'latest').read_text().strip()
        assert (d/'exit.code').read_text().strip()==('1' if name in ['ablate-main','ablate-ref'] else '0')
        files['logs/'+name+'.txt']=(d/'output.log').read_text().replace(str(Path.home()),'~').encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);path=root/'fw-2x2.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():z.writestr(k,v)
        with zipfile.ZipFile(path) as z:
            assert z.testzip()==None
            z.extractall(root)
        subprocess.run([sys.executable,'analysis.py','--final'],cwd=root/'transfer/factorial',check=True)
        for k,v in files.items():assert (root/k).read_bytes()==v,k
        shutil.copyfile(path,Path.cwd()/path.name)
        (Path.cwd()/'fw-2x2.md').write_text(content)
        print('OK',len(files))
if __name__=='__main__':main()
