from audit import get,avg,raw,summary,tasks,csv,json,Path,boot
import statistics as st
def render():
    names={'match':'首尾相等','order':'首位大于末位','cue':'固定首位关联'}
    modes=dict(base='无示例',init='仅初始化',random='错配快权重',fw='只留快权重',full='只看全量示例',cls='完整 CLS',long='原版多步',supervised='直接监督',shuffled='错配监督')
    splits=dict(seen='原题',near='新组合',far='新数字')
    sets=['','extra_','cross_']
    scores={(p,r['task'],r['split'],r['method']):r for p in sets for r in get(p+'scores')}
    assert len(scores)==128 and all(int(r['seeds'])==(12 if not p else 6) for (p,t,g,a),r in scores.items())
    def pct(x):return f'{float(x):.1f}%'
    def interval(r,k='accuracy'):
        return f"{pct(r[k])} [{float(r['lo']):.1f}, {float(r['hi']):.1f}]"
    def diff(r):
        return f"{float(r['diff']):+.1f} 个百分点 [{float(r['lo']):+.1f}, {float(r['hi']):+.1f}]"
    def val(p,t,g,a,ci=False):
        row=scores[p,t,g,a]
        return interval(row) if ci else pct(row['accuracy'])
    fits=get('fits');extra=get('extra_fits')
    main_d={(r['task'],r['split'],r['method']):r for r in get('diagnostics')}
    comp={(r['dataset'],r['task'],r['split'],r['x'],r['y']):r for r in get('exploration')}
    assert len(fits)==72 and len(extra)==36
    assert all(r['kept_all']=='True' and r['tokens']=='396' and float(r['ttt_steps_run'])==2 and float(r['bad_steps'])==2 for r in fits)
    assert all(float(main_d[t,g,'fw']['a_pct'])==100 for t in tasks for g in splits)
    assert all(float(r['holm_p'])==1 for r in get('tests'))
    assert all(scores['',t,g,'fw']['same']=='192' for t in tasks for g in splits)
    assert all(scores['',t,g,'fw']['ties']=='0' for t in tasks for g in splits)
    assert sum(r['official_ab']=='True' for r in fits)==70
    cf=comp['cross','match','repeat_letters','supervised','shuffled']
    doc=[]
    def line(s=''):doc.append(s)
    def table(header,rows):
        line('| '+' | '.join(header)+' |')
        line('|:---|'+'---:|'*(len(header)-1))
        for row in rows:line('| '+' | '.join(row)+' |')
        line()
    def basic(prefix,arms,ci):
        table(['规则','题型']+[modes[a] for a in arms],[[names[t],splits[g] if t!='cue' or g!='far' else '新干扰项']+[val(prefix,t,g,a,a in ci) for a in arms] for t in tasks for g in splits])
    line('# 只留下快权重，7B 模型还能按新学的规则回答吗？\n')
    line('本机实测 · Qwen2.5-7B-Instruct · Hybrid CLS-v2 · BF16 · RTX 3090 Ti 24 GB\n')
    line('**预设主检验未通过。** 在首尾相等、首位大于末位两项任务上，原版快权重独立作答均为 192/384。两项各有 192 对反向测试，没有一对能在标签对调前后都答对。原题也只有 50%。这次首先暴露的是模型无法单靠更新后的权重输出所学标签，尚不能把失败单独归因于抽象推理。\n')
    line(f"**探索性结果。** 换成直接监督同一组低秩模块后，新数字相等题为 {val('extra_','match','far','supervised')}，错配监督为 {val('extra_','match','far','shuffled')}。在另一批种子上，只用数字训练、用控制重复次数的字母测试，直接监督为 {val('cross_','match','repeat_letters','supervised')}，错配为 {val('cross_','match','repeat_letters','shuffled')}。这项改动同时改变训练目标、初始化和更新约束，结果不能计入原版 CLS。\n")
    line('## 1　怎样把原题记忆、标签偏好和关系迁移分开\n')
    line('每轮随机抽 6 个数字，生成 48 条正负各半的示例。只告诉模型每行要输出 A 或 B，隐藏规则。例如在相等任务中，第一轮给出“1 4 1 ⇒ B、1 4 2 ⇒ A”，另一次重新拟合时给出相反答案。测试输入完全一样。若模型总是倾向某个标签，或者仅凭预训练知识判断相等，它无法同时答对两个版本。这里的“新”以本轮训练数据为准，无法排除模型预训练中见过同类关系。\n')
    line('- 每轮各测 16 道训练原题、16 道旧数字新组合、16 道未参与训练的数字组成的新题。相等题中每个位置的数字在两类中出现次数一致。大小题排除相等，正反向成对，近迁移也排除训练过的无序首尾组合。')
    line('- 简单关联对照只有两个可用首位，首位决定标签。远迁移只换后两位干扰项。错配对照在每个真类内翻转一半示例，维持类别平衡。每次独立拟合，查询时不学习。')
    line('- 只留快权重时，查询只有统一英文任务说明和待分类行，去除演示、KV 缓存及其他记忆。按下一 token 的 A、B 得分二选一，平分取 A。全词表首选、分数和每题预测也已存档。\n')
    line('## 2　主实验 · 12 个随机种子\n')
    line('种子 2201–2212。每格 12 × 16 × 2 = 384 次判定。方括号是按种子整组重采样 20,000 次的 95% 百分位区间。全部结果含两个标签方向。\n')
    basic('', ['fw','full','cls'],['full','cls'])
    line('无示例、仅用超网络初始化、错配快权重三组在所有格均为 50%。原版只留快权重时，三类任务共 3,456 个预测全部为 A，且没有平分。两项主任务新数字题的全词表首选也全是 A。所有种子的准确率均相同，因此样本 bootstrap 区间退化为 [50, 50]，不能解释为未来表现的精确界限。\n')
    line('首次推理前将主方案、生成器和题集做了本地 SHA-256 记录。预设标准为每项新数字准确率至少 60%，且相对机会水平、仅初始化和错配训练三项均显著。按种子配对的单侧精确符号翻转检验共六项，用 Holm 校正。六个平均差均为 0 个百分点，校正后 p 均为 1。这个结果不构成等效性证明。\n')
    line('**示例可见时的解释。** 每份演示连说明共 396 token，72 次拟合均完整保留，低于 1,536 token 上限。“只看保留示例”与“只看全量示例”复用相同前向结果。完整 CLS 同时引入快权重和量化 KV，因此两列差距不能单独归因于权重。相等和大小两项的配对差分别为 '+ '、'.join(diff(comp['main',t,'far','cls','full']) for t in tasks[:2])+'。\n')
    line('**是否只是 A 偏好？** 探索性检查用 B 减 A 的分数做排序，每个种子和标签方向单独算 AUC，再取平均。另以本轮 16 道原题分数均值作阈值，不用测试答案。平分记半分。\n')
    table(['新数字任务','快权重 AUC（%）','去偏后准确率','两方向都正确'],[[names[t],f"{float(r['auc']):.1f} [{float(r['auc_lo']):.1f}, {float(r['auc_hi']):.1f}]",pct(r['centered']),'0 / 192'] for t in tasks[:2] for r in [main_d[t,'far','fw']]])
    line('排序和去偏读数也接近机会水平。它们仅检验输出端，无法排除隐藏状态中存在未被读出的信息。\n')
    line('## 3　探索性对照 · 增加更新次数，或直接训练分类答案\n')
    steps=[int(float(r['long_steps'])) for r in extra]
    line(f'看过部分主结果后，用新种子 3201–3206 另跑，每格 192 个预测。原版从每块 1 步改到每块最多 8 步，日志记录实际总步数为 {min(steps)}–{max(steps)}，中位数 {st.median(steps):g}。直接监督将同样 48 行拆成独立问题，只计算 A/B 两类交叉熵。每批 12 题，共 4 轮 16 步，AdamW 学习率 0.0006。后两种方法计算量并未精确匹配。\n')
    basic('extra_',['fw','long','supervised','shuffled','full'],['supervised'])
    table(['新数字或新干扰项','监督减错配（配对 95% 区间）','胜 / 平 / 负（种子）','监督两方向都对','监督全词表答对'],[[names[t],diff(z),' / '.join(z[k] for k in ('wins','ties','losses')),r['both']+' / 96',pct(r['exact_pct'])] for t in tasks for z in [comp['extra',t,'far','supervised','shuffled']] for r in [scores['extra_',t,'far','supervised']]])
    line('二选一测标签相对偏好，全词表要求模型直接把正确标签排第一。直接监督未对其他词计算损失，两种指标可能相差很大。只有六个种子，区间不能反映所有任务或提示的变化。\n')
    more_d={(r['task'],r['method']):r for r in get('extra_diagnostics') if r['split']=='far'}
    table(['新数字排序诊断','原版 AUC','原版多步 AUC','多步去偏准确率','监督 AUC'],[[names[t],pct(more_d[t,'fw']['auc']),pct(more_d[t,'long']['auc']),pct(more_d[t,'long']['centered']),pct(more_d[t,'supervised']['auc'])] for t in tasks[:2]])
    line('AUC 允许分数整体偏向一个标签。若排序改善而准确率不变，说明模型的相对分数可能带有信息，尚未稳定转成可用的答案。该诊断未做多重检验校正。\n')
    line('### 大小题的捷径检查\n')
    line('事后只用 48 个训练答案，枚举首位分界点 0–8 及标签方向，选择训练分数最高者。该模型完全忽略末位。每四题由同一组三元组的首尾交换与标签反转构成。四题全对要求两种变化都跟对，但部分题仍可被单一阈值解决。\n')
    rows=get('order_shortcut')
    table(['分组','方法','新数字准确率','四题全对比例'],[[label,modes.get(a,'只看首位的阈值'),pct(avg(float(r['accuracy']) for r in sub)),pct(avg(float(r['quartets']) for r in sub))] for stage,label,methods in [('main','主实验',['fw','full','first_digit_threshold']),('extra','追加',['supervised','first_digit_threshold'])] for a in methods for sub in [[r for r in rows if r['dataset']==stage and r['method']==a]]])
    line('主实验中，给全量示例仍未超过只看首位的基线。追加实验中，直接监督的准确率高于这个捷径，但四题全对比例仍略低于它，因此不能确认模型稳定地比较了两端。\n')
    changes=get('order_one_digit')
    def count4(stage,a,pos):
        sub=[r for r in changes if r['dataset']==stage and r['method']==a and r['changed']==pos]
        return str(sum(int(r['both_worlds_both_correct']) for r in sub))+' / '+str(len(sub))
    line('进一步从已有测试题中找出只改动一个数字就应换标签的题对。固定另外两位，要求两个输入在两种标签方向上全部正确。题对数量少，可能共享输入，以下只报告计数。\n')
    table(['分组','方法','仅改变首位','仅改变末位'],[[label,modes.get(a,'只看首位的阈值'),count4(stage,a,'first'),count4(stage,a,'last')] for stage,label,methods in [('main','主实验',['fw','full','first_digit_threshold']),('extra','追加',['supervised','first_digit_threshold'])] for a in methods])
    line('## 4　探索性跨符号验证 · 排除“看到重复就选正类”\n')
    line('看到早期监督结果后，另用种子 4201–4206。只训练数字首尾相等，再测试新数字及其一一对应的随机大写字母，排除 A、B。后两行进一步限制每道题都恰有一个符号出现两次，如 D F D 对 D D F 或 D F F。每一列的符号频数在两类中仍完全相同。不合并四行计样本量。\n')
    table(['输入','原版快权重','直接监督 [95% 区间]','错配监督','全量数字示例','监督两方向都对','监督全词表答对'],[[label]+[val('cross_','match',g,a,a=='supervised') for a in ['fw','supervised','shuffled','full']]+[r['both']+' / 96',pct(r['exact_pct'])] for g,label in [('digits','新数字'),('letters','新字母'),('repeat_digits','固定重复次数的数字'),('repeat_letters','固定重复次数的字母')] for r in [scores['cross_','match',g,'supervised']]])
    line(f"重点比较最后一行。监督减错配为 {diff(cf)}，6 个种子中 {cf['wins']} 胜、{cf['ties']} 平、{cf['losses']} 负。此轮没有并入主检验。任务仍固定三个位置、同一分隔符，不能据此推断可学任意新规则。\n")
    line('只看数字与改用字母的差距，可估计模型对符号的依赖。控制重复次数能排除仅检测任意重复的策略，但无法区分模型新学了相等关系，还是学会调用已有的相等判断并给它配上本轮标签。\n')
    line('## 5　实验边界和复核\n')
    line(f"- 主模型参数冻结。使用 256 token 分块、32 MiB 记忆预算、112 个投影模块、秩 32、INT8 快权重打包和 BF16 推理。原版对序列执行加权下一词预测，72 次均执行 2 步，其中 {sum(float(r['ttt_trust_region_clamps'])>0 for r in fits)} 次记录到更新范数裁剪。直接监督另用了零 B 初始化并取消原版更新范数约束，保留梯度裁剪。仅凭这些读数不能断言瓶颈就是裁剪。")
    line('- 各轮前后无适配器的输出一致。对完整 CLS 每次抽查首道远迁移题，用单条官方查询核对批量预测，70/72 一致。两处差异均在大小题，批量 A/B 平分，单条 B 高 0.125。保留批量口径。该抽查不覆盖所有条件。')
    line('- 三轮分别保存 24,192、8,640、3,840 条判定记录，含共享对照和重复输入。推断单位是种子。题集为合成数据，各轮只保证相对于当轮训练未见，不能推断开放任务、长文压缩或一般智能的上限。')
    line('- 下一步可固定相同初始化、步数、批次和学习率，交叉开关“仅答案损失”和“范数约束”，另用随机指定的比较位置做盲测，以区分固定位置捷径、目标函数与更新幅度。\n')
    line('复现包中的 README.md 给出离线核算和 GPU 复跑方法。主检验见 tests.csv，逐题记录见 trials.csv、extra_trials.csv 和 cross_trials.csv。')
    return '\n'.join(doc)+'\n'
if __name__=='__main__':print(render())
