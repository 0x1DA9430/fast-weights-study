# Fast Weights 五种题型留出

解压后查看 fw-shape.md 与 fw-shape.png。这里的“留出”指整个适配过程均未见过一种相等结构。测试还区分数字是否出现过。冻结 Qwen2.5-7B-Instruct，采用监督式快权重更新。

## 不需要 GPU 的复核

从解压根目录在 WSL / Linux 的 Python 3.12 环境中执行，保留 LF 换行。重算使用 NumPy。单独运行 shape_audit.py 可用标准库验证已有结果。

~~~bash
sha256sum -c SHA256SUMS
cd transfer/shape_holdout
python shape_score.py --final
python diagnostics.py
python shape_audit.py
~~~

另装 Matplotlib 与可用中文字体后，可用 python shape_plot.py 重绘。默认字体为 msyh.ttc，也可设置环境变量 ZH_FONT。shape_package.py 负责本机归档，不是复核的依赖。

## 设计和数据

- plan.md 为运行前方案，locked.sha256 固定主方案、输入数据、训练实现与依赖。这是本机完整性记录，没有外部公证时间戳。diagnostics.md 记录查看首个种子后增加的描述性汇总。
- design.py 生成 cases.json，种子为 11401–11412。每个种子内，examples 为 48 条完整训练行，indices[留出形态][0 或 1] 分别是两条规则在该折使用的输入行索引。batches 为 16 步使用的训练位置，order 为组别执行顺序。indices 和 batches 均从零编号。tests.far 为 4 个新数字上的 64 个三元组，tests.old 为 6 个训练数字上的 216 个三元组。old 在整类留出格不含任何训练题，非留出格可能包含训练原题。
- 形态码使用不同字母代表不同数字。xxx 三位全同，xxy 仅前两位相同，xyx 仅首尾相同，xyy 仅末两位相同，xyz 三位全异。两条规则下的正确标签对依次是 BB、BA、AB、AA、AA。R12 与 R13 分别比较前两位、首尾。A 为不相等，B 为相等。组名下划线后的 full 表示看过全部五类，其余表示训练中完全排除的形态。S12、S13 是相同输入上的约束打乱对照，noise 按源索引保存 0/1 标签，重复行的答案保持一致。每种可见形态内标签等频，按真规则打分。
- 每个种子的 data/*.json 保留四十八行源输入的词元 train_ids，各折实际使用行由上述 indices 选择。query_ids 为测试输入。所有查询顺序为 far 然后 old。targets 为 A 和 B 的词元 ID。initial 用于核对各组首批相同题的更新前分数。baseline 为冻结底座。fits 的 pred 和 baseline 每行包含 A 的 logit、B 的 logit、全词表最高分词元 ID。unchanged 是适配器移除后底座复测相同的标志。各组更新前损失、正确数和梯度范数为 loss、correct、grads。norm 是打包前模块范数，clamps 为裁剪计数。包中不含底座或适配器权重。
- shape_score.py 输出 trials.csv 逐题记录，在每条记录内并列同一输入在两套权重下的输出。冻结底座没有规则提示，只运行一份相同预测。fits.csv 记录适配过程，fit_accuracy 是最终适配器在实际训练行、相对于实际训练标签的准确率。cells.csv 为种子内的完整矩阵。matrix.csv 为跨种子的矩阵，omit 指训练时留出的类别，shape 是测试类别，R 是真标签，S 是打乱，base 是底座。每个种子有 12 个模型对条件，2 个测试数字集，5 类测试形态。
- clusters.csv 和 scores.csv 分别为按种子和跨种子汇总。mode 为 full 时用完整模型，hold 和 noise 分别取留出和打乱的对角格，base 取底座。kept 表示该折对其余四种形态的等权平均，full_kept 取完整模型同一组四类的平均。group 为形态或汇总类别。equal 五类等权，conflict 对 xxy 和 xyx 等权，agree 对其余三类等权，pair_balanced 沿用上轮的 BB、BA、AB、AA 四类等权且 AA 内 xyy、xyz 等权。natural 以 4、12、12、12、24 为权重，按 64 题实际题数平均，仅用于新数字。在 kept 的汇总行中，group 指对哪些留出折取平均。
- acc12、acc13 为指定规则的 A/B 二选一正确率，同分取 A。both 为同一输入两条规则均正确的比例。exact12、exact13、both_exact 要求全词表第一名严格命中指定词元。valid 是首选词元属于 A 或 B 的比例，ties 为平分率。change 为两种规则预测不同的比例。both_wrong 表示两个预测都错。AA、AB、BA、BB 为对应预测对占比，左侧字母是前两位规则。所有率以百分数报告。lo 和 hi 是对种子整组重采样的逐项 95% 百分位区间。
- tests.csv 和 paired.csv 是八项主检验及逐种子差值，使用新数字上的双对率。full-hold 为完整减留出，hold-noise 为留出减打乱，正值表示左项较高。diagnostics.csv 及 diagnostics_paired.csv 是附加分析。positive 和 negative 分别为正确答案是 B 和 A 的形态与规则组合的平均正确率。single 是十种组合等权，balanced_single 把 B 与 A 两组等权。AA_rate 为两个都选 A 的比例，B_rate 是单一预测选 B 的比例。delta 中 loss 是主指标损失，other_loss 是其余四类损失，excess_loss 是前者减后者。old-far 是旧数字分数减新数字分数。所有差值为百分点。
- shape_audit.py 用独立代码按逐题整数计数、每类统一缩放为 24 份，校对形态排除、位置数字频次、标签约束、逐题输出、关键均值及配对检验。统计检验的两套实现分别枚举符号组合与离散和分布。

## 在本机重新训练

模型路径 ~/ai/models/Qwen2.5-7B-Instruct。环境与模型版本分别见 versions.txt 和 manifest.json。上游代码来自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。本项目改用了带监督的独立样例适配，不等同于上游自监督设置。

从解压后的 transfer/shape_holdout 执行，以下命令使用新的运行目录。硬件和软件差异可能导致数值变化。每完成一个种子会保存 JSON，重启训练可跳过完整的种子。

~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/shape_holdout"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md *.sha256 cases.json "$dst/transfer/shape_holdout/"
cd "$dst/transfer/shape_holdout"
pwd
python train.py
python shape_score.py --final
python diagnostics.py
python shape_audit.py
~~~
