raise SystemExit("Retired exporter. Do not collect logs or redistribute upstream files.")
from analysis import *
from verify import audit
import zipfile,tempfile,subprocess,shutil,importlib.metadata as md,os
def build(final=True):
    scores,z,steps,cv,mat,docs=run(final)
    out=[]
    line=out.append
    def tab(header,rows):
        line('| '+' | '.join(header)+' |')
        line('|:---|'+'---:|'*(len(header)-1))
        for row in rows:line('| '+' | '.join(map(str,row))+' |')
        line('')
    def pc(v):return f'{v:.1f}%'
    def ci(r):return f"{r['accuracy']:.1f}% [{r['accuracy_lo']:.1f}, {r['accuracy_hi']:.1f}]"
    def diff(x):
        m,l,h=x
        return f'{m:+.1f} [{l:+.1f}, {h:+.1f}]'
    def yn(flag):return '通过' if flag else '未通过'
    names={'step':'两段常数','linear':'直线','log':'对数','quadratic':'二次曲线'}
    r={(a['k'],a['split']):a for a in scores}
    N=z['n'];y=mat('far');full=mat('full');matched=mat('matched');base=mat('frozen')
    cut=z['cut'];jump=z['largest_drop_at'];k0=r[0,'far'];k11=r[11,'far']
    line('# 训练时能看几条示例，会怎样影响 Fast Weights？\n')
    line(f'Qwen2.5-7B-Instruct · BF16 · RTX 3090 Ti · 16 步监督更新 · 首尾相等 · {N} 个配对种子 · 12 个可见范围\n')
    line(f"**无示例迁移。** 在从未出现过的数字上，训练时看不到其他行的模型答对 {pc(k0['accuracy'])}，每次能看 11 行的模型答对 {pc(k11['accuracy'])}。0 条减 11 条的配对差为 {diff(z['endpoint'])} 个百分点，校正后 p = {z['holm_endpoint']:.4f}。\n")
    line(f"**转折位置。** 两段常数模型将曲线分在 {cut-1} 条和 {cut} 条之间。这个候选{'满足' if z['passed'] else '未满足'}全部预设判据。样本中相邻均值下降最多的是 {jump-1} → {jump} 条，降了 {steps[jump-1]['drop']:.1f} 个百分点。后者是扫描后的描述，不能单凭它确定临界点。\n")
    if (home/'interpretation.md').exists():line((home/'interpretation.md').read_text())
    line('![训练可见条数与全新数字准确率](fw-window.png)\n')
    line('## 1　同一题在不同记忆条件下的表现\n')
    line('每个数字 k 指每道训练题能看到的完整示例数。每档是相同的 8 组训练题与反向标签，按种子配对。问题都由该次训练没见过的四个数字组成。每组 16 道题、两个相反标签版本。主指标比较 A、B 得分，平分取 A。括号为按种子重采样的 95% 逐点区间。\n')
    line('“只留权重”移除全部示例及 KV。“给回 k 条”使训练和查询时示例数一致。“固定给 11 条”把所有适配器放到相同查询提示下。“只给 k 条”使用冻结底座，可观察不写入权重时的上下文学习。查询全程无梯度更新。\n')
    tab(['训练 k','只留权重 [95% 区间]','给回 k 条','固定给 11 条','只给 k 条（底座）','给回 k 条相对无示例'],[[k,ci(r[k,'far']),pc(matched[:,k].mean()),pc(full[:,k].mean()),pc(base[:,k].mean()),diff(stats(matched[:,k]-y[:,k]))] for k in range(12)])
    line(f"固定给 11 条时，训练 k=11 相对 k=0 的差值为 {diff(stats(full[:,-1]-full[:,0]))} 个百分点。固定给 11 条的恢复幅度在两个端点之差（k=11 减 k=0）为 {diff(stats((full[:,-1]-y[:,-1])-(full[:,0]-y[:,0])))} 个百分点。恢复幅度会受到起始分数和天花板影响。\n")
    line('## 2　怎样判断临界点\n')
    line('预先把临界点定义为可复现的单次陡降。对每个可能的相邻边界，分别拟合左右两个平台，选合计平方误差最小者，平局取最左。每次重采样抽取一整条种子曲线，同时保留 12 档及相反映射。下表中四项需要全部通过。\n')
    g=z['criteria'];frac=z['stability']
    tab(['预设判据','实际值','结果'],[
      ['候选边界的相邻下降至少 10 个百分点',f"{steps[cut-1]['drop']:.1f} 个百分点",yn(g['drop'])],
      ['20,000 次重采样至少 70% 选中同一边界',pc(frac*100),yn(g['stable'])],
      ['留出种子时，阶梯模型误差至少低 10%',f"相对最优平滑曲线变化 {(z['relative_mse']-1)*100:+.1f}%",yn(g['cv'])],
      ['最大绝对残差变化位于该边界、向下且校正后 p < 0.05',f"边界 {z['max_residual_at']-1} → {z['max_residual_at']}，p = {z['holm_scan']:.4f}",yn(g['scan'])]])
    line('![候选切点、平滑趋势与标签方向](fw-window-check.png)\n')
    line('**留一整种子验证。** 每次用其余种子的均值拟合，重新选切点，再预测被留出种子的全部 12 个点。平滑模型也只在训练折拟合。以下是留出预测误差，单位为百分点的平方，越小越好。\n')
    tab(['模型','平均 MSE','最低单折','最高单折'],[[names[a],f"{z['mse'][a]:.2f}",f"{min(v[a] for v in cv):.2f}",f"{max(v[a] for v in cv):.2f}"] for a in ['linear','log','quadratic','step']])
    line('**相邻变化。** 正数代表增加一条后准确率下降。超额降幅是扣除二次平滑趋势后的相邻下降。区间未校正多重比较。切点频率是对模型选择稳定性的估计，不等于该位置为真实断点的概率。\n')
    tab(['条数变化','降幅 [95% 区间]','下降 / 持平 / 上升','超额降幅','切点频率'],[[f"{a['cut']-1} → {a['cut']}",diff([a['drop'],a['lo'],a['hi']]),f"{a['positive']} / {a['zero']} / {N-a['positive']-a['zero']}",f"{a['excess']:+.2f}",pc(100*a['frequency'])] for a in steps])
    line(f"端点检验原始 p = {z['p_endpoint']:.4f}。扫描检验先逐种子拟合二次趋势，计算相邻残差的平均变化，再在 11 个边界上取绝对最大值。枚举全部 2⁸ 个种子层面的正负号组合，逐次重新取最大值，原始 p = {z['p_scan']:.4f}。两项双侧检验一起做 Holm 校正。检验假设零效应下配对差或残差曲线可对称翻转。其余比较均为描述性分析。\n")
    line('## 3　仅看准确率可能漏掉什么\n')
    line('全词表要求正确标签排在所有词元的第一位。双向命中要求同一题在相反标签下均正确。AUC 对每轮 B 减 A 的分数排序，分开计算两个标签方向再平均。AUC 高而准确率低提示可能仍有排序信号。最后两列给出不同标签映射下的准确率。\n')
    tab(['k','原题','新组合','新数字全词表','双向命中','AUC','相等选 B','相等选 A'],[[k,pc(r[k,'seen']['accuracy']),pc(r[k,'near']['accuracy']),pc(a['exact']),f"{a['both']}/{16*N}",pc(a['auc']),pc(a['trueB']),pc(a['trueA'])] for k in range(12) for a in [r[k,'far']]])
    from explore import explore
    sec,mse2=explore(mat)
    def coef(x):
        a=sec[x]
        return diff([a['estimate'],a['lo'],a['hi']])
    line('### 第一条示例之后，分数是否还在变？（探索性）\n')
    line('看过前三条完整曲线后，补充检查第一步与后续趋势。第一列取 0 条减 1 条，正值代表首次开放示例后下降。第二列对每个种子的 1–11 条拟合直线，再平均斜率。负值代表继续增加示例时呈下降趋势。单位为百分点或百分点/条。\n')
    tab(['口径','0 减 1 [95% 区间]','1–11 斜率 [95% 区间]'],[[name,coef(k+'.0-1'),coef(k+'.tail_slope')] for name,k in [('无提示二选一','far'),('相等选 A','trueA'),('相等选 B','trueB'),('无提示全词表','exact'),('无提示 AUC','auc'),('给回 k 条','matched'),('固定给 11 条','full'),('只给 k 条，无适配器','frozen')]])
    line(f"把 0 条单列，其余 1–11 条拟合一条直线，留一整种子 MSE 为 {mse2:.2f}。这种模型和标签方向分解是看过部分数据后提出的，只用于解释曲线，不能推翻或替代预设的切点判据。\n")
    line('## 4　训练记录与复核\n')
    line('在线准确率和损失在每个小批次更新前计算。末轮在线正确率高，不能保证离开上下文后仍答得出来。模块范数为打包前平均有效权重增量，梯度范数在裁剪前计算。\n')
    tab(['k','首轮在线','末轮在线','末轮损失','平均梯度范数','模块范数'],[[k,pc(v['first_acc']),pc(v['last_acc']),f"{v['last_loss']:.4f}",f"{v['gradient']:.3f}",f"{v['norm']:.4f}"] for k in range(12) for v in [r[k,'far']]])
    line('- 每种子 48 条平衡训练示例，6 个训练数字与 4 个测试数字互斥。每列单个数字在两类中的频次一致。每个种子从相同底座分别用相等选 B、相等选 A 训练。随机种子 7201–7208，档位执行顺序随机。')
    line('- 每个训练序列含 11 个候选示例和 12 道目标题，每行 20 个 token。候选来自同轮打乱后的另一批，不能与目标重合。仅开放候选末 k 行，12 个目标彼此隔离并共享位置编号，始终固定 460 token。掩码从每一层切断不可见行，不能通过中间行绕行。上一轮连续条件每题只见 0 到 11 条，平均 5.5 条，本轮 k=11 时每题都见 11 条，两个端点不能直接合并。')
    line('- 测试时的 11 条候选取自第一批训练目标的前 11 条，各档共享后缀。同一题集可能受示例顺序、分布和标签方向影响。只有 8 个独立种子，不能把每条判定视为独立重复。')
    line('- 冻结 Qwen2.5-7B-Instruct，112 个注意力投影，秩 32，零 B 初始化，AdamW 0.0006，梯度裁剪 1.0，每模块范数上限 0.15，打包前 0.1455，INT8 存储、BF16 读出。每次 4 轮、16 步、192 个监督目标、7,360 个物理输入 token。只对 12 道目标的标签做 A/B 两类交叉熵。')
    line(f"- 共 {len(docs)*2} 次拟合，{len(docs)*2*16*6:,} 条评分记录（含相同条件复用）。GPU 峰值按 PyTorch 分配量计为 {max(d['peak'] for d in docs):.2f} GiB。训练前首批反转不可见标签后 A/B 分数逐值不变，非零档反转可见标签后分数有变化，移除适配器后底座回到初始预测。")
    line('- 结果只适用于本任务和这套监督训练方式。可见行数还影响梯度路径和推理输入是否匹配。无示例表现是可独立读出的行为指标，无法直接量出参数里储存了多少信息。未通过单跳判据也不排除较宽的过渡带、多个小台阶或非线性变化。\n')
    line('复核说明见 transfer/window_exp/README.md。预设方案见 plan.md，原始曲线见 scores.csv 和 clusters.csv。')
    return '\n'.join(out)+'\n'
def main():
    content=build()
    audit()
    from figure import render,diagnostic
    render(home/'fw-window.png')
    diagnostic(home/'fw-window-check.png')
    files={'fw-window-check.png':(home/'fw-window-check.png').read_bytes(),'fw-window.png':(home/'fw-window.png').read_bytes()}
    for folder,pattern in [(home,'*.py'),(home,'*.md'),(home,'*.sha256'),(home,'*.txt'),(home,'*.csv'),(home,'cases.json'),(home,'summary.json'),(home/'data','*.json'),(home.parent,'dataset.py'),(home.parent,'run.py'),(home.parents[1],'run7b.py'),(home.parents[1],'LICENSE'),(home.parents[1],'manifest.json'),(home.parents[1]/'hybrid_cls_v2','*.py'),(home.parents[1]/'benchmarks','reproduce_o1_kvcache.py')]:
        for p in folder.glob(pattern):files[str(p.relative_to(home.parents[1]))]=p.read_bytes()
    files['fw-window.md']=content.encode()
    files['versions.txt']=('\n'.join(k+'=='+md.version(k) for k in ['numpy','transformers','tokenizers','torch','safetensors','matplotlib','pillow'])+'\n'+sys.version).encode()
    for name in ['fw-window']:
        path=home.parents[3]/'logs'/name
        d=path/(path/'latest').read_text().strip()
        assert (d/'exit.code').read_text().strip()=='0'
        files['logs/'+name+'.txt']=(d/'output.log').read_text().replace(str(Path.home()),'~').encode()
    files['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+'\n' for k,v in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);path=root/'fw-window.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in files.items():z.writestr(k,v)
        with zipfile.ZipFile(path) as z:
            assert z.testzip()==None
            z.extractall(root)
        subprocess.run([sys.executable,'analysis.py','--final'],cwd=root/'transfer/window_exp',check=True)
        subprocess.run([sys.executable,'verify.py'],cwd=root/'transfer/window_exp',check=True)
        subprocess.run([sys.executable,'explore.py','--final'],cwd=root/'transfer/window_exp',check=True,stdout=subprocess.DEVNULL)
        for k,v in files.items():assert (root/k).read_bytes()==v,k
        shutil.copyfile(path,Path.cwd()/path.name)
        (Path.cwd()/'fw-window.md').write_text(content)
        shutil.copyfile(home/'fw-window.png',Path.cwd()/'fw-window.png')
        shutil.copyfile(home/'fw-window-check.png',Path.cwd()/'fw-window-check.png')
        print('OK',len(files))
if __name__=='__main__':main()
