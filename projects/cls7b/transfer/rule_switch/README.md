# 固定相等标签、切换位置关系

主报告在根目录 fw-rules.md，附图 fw-rules.png。复核无需 GPU 和模型。保留 LF 换行，在解压目录使用 Python 3.12 和 NumPy 运行以下命令。

~~~bash
sha256sum -c SHA256SUMS
cd transfer/rule_switch
python score_rules.py --final
python audit_rules.py
~~~

单独执行 audit_rules.py 只需 Python 标准库及现有 CSV。绘图执行 python rule_figure.py，另需 Matplotlib 和中文字体，默认字体 msyh.ttc，可用 ZH_FONT 指定本机文件。rule_package.py 是本机归档脚本，重算不需要运行。

## 文件及含义

- plan.md 为主方案。locked.sha256 在启动训练前固定方案、数据、训练代码与依赖，仅用于本地校验，无外部公证时间戳。design.py 生成 cases.json。每项含 seed、训练和测试数字、48 行训练输入 examples、各组标签 labels、16 批样本索引 batches、训练顺序 order、查询 tests。R12 比较第 1、2 位，R13 比较第 1、3 位，0 对应 A，1 对应 B。S12、S13 是相应的约束打乱组，保留同一输入的重复标签和四类标签对的总频数。每个种子有四次独立适配。底座保持冻结。
- data 下每个 JSON 包含一个种子的四次适配。train_ids 和 query_ids 仅含任务说明、三元组、箭头，不含标签。targets 给出 A/B 词元 ID。initial 是四组核对相同的首批更新前分数。baseline 和 fits 下各组的 pred 按 far、near、seen 排列，对应 tests 中 64 道新数字题、174 道旧数字未见组合、42 道唯一原题。每条记录包含 A 与 B 的 logit 和全词表首个词元的最高分 ID。每组还保留更新损失 loss、在线命中数 correct、梯度范数 grads、权重增量范数 norm 及裁剪次数 clamps。unchanged 表示重测的底座输出未变。
- fits.csv 汇总各次训练。trials.csv 含逐题结果，source 为 R、S 或 base，rule 给出评分规则。每种子底座只产生一组预测，重复按两套目标规则评分。S 的正确性相对目标规则，不相对打乱后的训练标签。clusters.csv 为每种子汇总，scores.csv 为跨种子平均和区间。contrasts.csv 为六项预设检验，paired.csv 保留种子内配对差。
- group 列中 xxx 表示三位全等，xxy、xyx、xyy 表示仅前两位、首尾、末两位相等，xyz 表示三位全异。far 有 4、12、12、12、24 题。macro 的形态权重分别是 1/4、1/4、1/4、1/8、1/8。conflict 对 xxy、xyx 等权，agree 按 1/2、1/4、1/4 汇总 xxx、xyy、xyz。AA 把 xyy、xyz 等权。natural 直接按题平均。near 没有 xxx，因此不报告完整宏平均。
- acc12 和 acc13 为 A/B 二选一准确率。both 是在两种规则下均正确的同题比例，change 是两次预测不同的比例，wrong_both 是两次都错。tie 记录平分率，同分选 A。top12、top13、top_both 是要求全词表首选词元恰好为正确标签时的结果。valid 表示首选属于 A 或 B。分数以百分数计。fixed12 和 flip12 是复用 R12 的二选一答案、或给 R13 所有问题一律翻转的模拟对照，无额外训练。blocks.csv 对每个种子每种条件列出 24 组有序互异数字，all_10 标示五种形态在两条规则下均正确，top_all_10 另要求全词表首选正确。组间复用了同一道题。
- audit_rules.py 用单独逻辑检查词元评分、分组、数据隔离和对照均衡性。给 64 题按形态赋整数权重 12、4、4、2、1，总数 192。由整数和的频次分布重算双侧精确检验和 Holm 校正，校验主结果。原始预测存储 A/B 分数及全词表第一名，不包含完整词表或适配器文件。
- 运行环境见 versions.txt。模型版本见 manifest.json。上游项目 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。这里更改了训练目标和样本组织。

## 在本机重新适配

从解压后的 transfer/rule_switch 执行。另需本地 Qwen2.5-7B-Instruct 模型和支持 BF16 的 GPU。默认权重目录为 ~/ai/models/Qwen2.5-7B-Instruct。使用现有 WSL 环境和新目录重训，不覆盖归档中的结果。各机器的具体数值可能随软硬件与数值精度变化。

~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/rule_switch"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md *.sha256 cases.json "$dst/transfer/rule_switch/"
cd "$dst/transfer/rule_switch"
pwd
python train.py
python score_rules.py --final
python audit_rules.py
~~~
