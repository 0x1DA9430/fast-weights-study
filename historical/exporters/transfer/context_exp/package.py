raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from analysis import *
import zipfile,tempfile,subprocess,shutil,importlib.metadata as md
def build():
    scores,eff,fits,docs=run(True)
    rows=[]
    line=rows.append
    def tbl(head,rs):
        line('| '+' | '.join(head)+' |')
        line('|:---|'+'---:|'*(len(head)-1))
        for r in rs:line('| '+' | '.join(map(str,r))+' |')
        line('')
    def pc(v):return f'{v:.1f}%'
    def ci(r):return f"{r['accuracy']:.1f}% [{r['lo']:.1f}, {r['hi']:.1f}]"
    arms=['A','B','C','D','base']
    names=dict(A='A · 2 步连续',B='B · 2 步隔离',C='C · 16 步连续',D='D · 16 步隔离',base='无适配器')
    r={(z['arm'],z['split']):z for z in scores}
    e={z['factor']:z for z in eff}
    assert set(z['tokens'] for z in fits)=={3840}
    line('# Fast Weights 的迁移效果取决于更新频率，还是示例之间的注意力？\n')
    line('Qwen2.5-7B-Instruct · BF16 · RTX 3090 Ti · 8 个新种子 · 64 次适配 · 首尾相等判断\n')
    line((home/'findings.md').read_text())
    line('## 1　只给快权重，能回答从未见过的题吗？\n')
    line('以下查询只包含统一说明和一个三元组，无示例、无示例 KV。测试数字完全不出现在本轮训练中。每个种子给出同一批训练示例的两种相反标签版本，分别重新拟合。二选一比较 A、B 两个词元，平分取 A。“双向命中”要求同一题在两次标签映射下都答对。“全词表”要求正确标签是所有词元中得分最高的一个。\n')
    tbl(['组别','原题','新组合','全新数字 [95% 区间]','双向命中','全词表','AUC'],[[names[a],pc(r[a,'seen']['accuracy']),pc(r[a,'near']['accuracy']),ci(x),str(x['both'])+'/128',pc(x['exact']),pc(x['auc'])] for a in arms for x in [r[a,'far']]])
    line('AUC 按每个种子和标签方向分别计算 B 对 A 的分差排序，再取平均。它能发现被固定标签偏好遮蔽的排序信息，但不能替代答题准确率。每格有 256 次判定，推断单位是 8 个种子。\n')
    line('## 2　配对差值\n')
    label=['多更新 (C+D−A−B)/2','隔离 (B+D−A−C)/2','交互 (D−C)−(B−A)','2 步时隔离 B−A','16 步时隔离 D−C','连续时多更新 C−A','隔离时多更新 D−B']
    tbl(['对比','百分点','95% 区间','胜 / 平 / 负','Holm p'],[[k,f"{x['diff']:+.2f}",f"[{x['lo']:+.2f}, {x['hi']:+.2f}]",f"{x['wins']} / {x['ties']} / {x['losses']}",str(x['holm']) or '—'] for k,x in zip(label,eff)])
    line('前 3 项为事先确定的主对比。对每个种子的差值做双侧精确符号翻转检验，枚举 256 种符号组合，Holm 校正，阈值 0.05。区间为 20,000 次按种子整组重采样的百分位区间，未做多重校正，不保证与精确检验结论一致。其余差值是描述性分析。胜平负按种子差值的正、零、负计数。\n')
    line('## 3　把示例给回来会怎样？\n')
    line('对同一批新数字题，把第一批训练样本的前 11 行放回提示。不再训练。给回示例后的成绩同时反映上下文和权重，另列冻结底座作为参照。\n')
    tbl(['组别','无示例','给 11 个示例','变化（百分点）','给示例后双向命中'],[[names[a],pc(r[a,'far']['accuracy']),pc(x['accuracy']),f"{x['accuracy']-r[a,'far']['accuracy']:+.1f}",str(x['both'])+'/128'] for a in arms for x in [r[a,'restored']]])
    for k,title in [('gain A-B','2 步'),('gain C-D','16 步')]:
        z=e[k];line(f"{title}时，连续组的恢复幅度减去隔离组为 {z['diff']:+.1f} 个百分点，配对 95% 区间 [{z['lo']:+.1f}, {z['hi']:+.1f}]。\n")
    line('恢复幅度受初始分数和天花板影响。即使给回示例后差距缩小，也不能单独证明内部学习机制。\n')
    line('### 标签方向诊断（事后分析）\n')
    with (home/'directions.csv').open(encoding='utf-8-sig') as f:
        dr={(z['arm'],z['match_label'],z['split']):pc(float(z['accuracy'])) for z in csv.DictReader(f)}
    tbl(['训练组','相等选 B','相等选 A','给示例后相等选 B','给示例后相等选 A'],[[names[a]]+[dr[a,b,g] for g in ['far','restored'] for b in 'BA'] for a in arms])
    line('## 4　训练期记录和控制\n')
    def mean(a,k):return np.mean([z[k] for z in fits if z['arm']==a])
    tbl(['组别','首轮在线正确率','末轮在线正确率','末轮平均损失','模块平均范数','平均裁剪次数'],[[names[a],pc(mean(a,'first_acc')),pc(mean(a,'last_acc')),f"{mean(a,'last_loss'):.4f}",f"{mean(a,'norm'):.4f}",f"{mean(a,'clamps'):.1f}"] for a in arms[:-1]])
    line('在线正确率是训练中每个小批次更新前的预测。连续组允许利用同批前文；隔离组不能。与测试时无示例的原题准确率应分开解释。\n'.replace('；','，'))
    line('- 种子 6201–6208。每轮从 10 个数字中抽取 6 个训练，剩余 4 个测试。48 个示例正负各半，每个位置的单个数字频次在两类相等。测 16 道原题、16 道旧数字的新组合、16 道全新数字题。不同种子之间可重复。')
    line('- 同一种子、同一标签方向的四组输入完全相同，每行 20 token，含重复说明、题目、答案和换行。4 轮，每轮随机排列后分 4 批，每批 12 行，共 3,840 个训练 token、192 个答案监督位置和 16 次前反向。每批重新开始，无跨批次缓存。')
    line('- 连续组每行可读之前的 0–11 行。隔离组额外屏蔽其他行。两组位置编号、输入长度、行内因果掩码和评分位置相同。每次在首批翻转全部答案做探针，隔离组所有答题分数逐值不变，连续组首行不变、后续分数有变化。')
    line('- 2 步组每 8 批取平均梯度后更新一次，有效每步 96 条，含重复；16 步组每批更新，有效每步 12 条。前反向预算固定，优化器步数、裁剪机会和梯度噪声不同，不能把效果解释为纯步数效应。'.replace('；','。'))
    line('- 冻结底座，在同一组 112 个注意力投影模块训练秩 32 的适配器。固定随机 A 矩阵和零 B 矩阵初始化、A/B 答案交叉熵、AdamW 0.0006、梯度裁剪 1.0、每模块范数上限 0.15、打包前 0.1455。INT8 打包后按 BF16 加载。组别执行顺序随机，处理前后冻结底座预测一致。')
    line('- 测的是监督适配器在这一种合成关系上的标签迁移。连续条件每行重复说明，每批 12 行，区别于原项目长文本自动路由及下一词元损失。不能从中直接推断原版 CLS 的全部失败原因，也无法证明模型从零获得相等概念。\n')
    line('复核方法见压缩包 transfer/context_exp/README.md。所有逐题预测和配对统计都可离线重算。')
    return '\n'.join(rows)+'\n'
def main():
    content=build()
    files={}
    for folder,pattern in [(home,'*.py'),(home,'*.md'),(home,'*.sha256'),(home,'*.txt'),(home,'*.csv'),(home,'cases.json'),(home/'data','*.json'),(home.parent,'dataset.py'),(home.parent,'run.py'),(home.parents[1],'run7b.py'),(home.parents[1],'LICENSE'),(home.parents[1],'manifest.json'),(home.parents[1]/'hybrid_cls_v2','*.py'),(home.parents[1]/'benchmarks','reproduce_o1_kvcache.py')]:
        for p in folder.glob(pattern):files[str(p.relative_to(home.parents[1]))]=p.read_bytes()
    files['report.md']=content.encode()
    files['versions.txt']=('\n'.join(k+'=='+md.version(k) for k in ['numpy','transformers','tokenizers','torch','safetensors'])+'\n'+sys.version).encode()
    for name in ['ctx-steps']:
        path=home.parents[3]/'logs'/name
        d=path/(path/'latest').read_text().strip()
        assert (d/'exit.code').read_text().strip()=='0'
        files['logs/'+name+'.txt']=(d/'output.log').read_text().replace(str(Path.home()),'~').encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);path=root/'fw-context-steps.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():z.writestr(k,v)
        with zipfile.ZipFile(path) as z:
            assert z.testzip()==None
            z.extractall(root)
        subprocess.run([sys.executable,'analysis.py','--final'],cwd=root/'transfer/context_exp',check=True)
        for k,v in files.items():assert (root/k).read_bytes()==v,k
        shutil.copyfile(path,Path.cwd()/path.name)
        (Path.cwd()/'fw-context-steps.md').write_text(content)
        print('OK',len(files))
if __name__=='__main__':main()
