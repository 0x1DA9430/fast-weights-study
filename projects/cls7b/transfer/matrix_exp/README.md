# Qwen2.5-7B-Instruct · 训练与查询示例数交叉实验

根目录 fw-matrix.md 为中文报告，配图为 fw-matrix.png 和 fw-matrix-controls.png。以下命令在 WSL 或 Linux 中运行。分析和校验无需模型或 GPU。

## 重算

从解压目录执行，保留 LF 换行，Python 3.12 和 NumPy 即可重算表格。verify.py 单独执行只需 Python 标准库和已经存在的 CSV。

~~~bash
sha256sum -c SHA256SUMS
cd transfer/matrix_exp
python analysis.py --final
python extra.py --final
python verify.py
~~~

重绘图形需要 Matplotlib 和中文字体。默认用 msyh.ttc，也可设置 ZH_FONT 为本地中文字体的绝对路径。

~~~bash
python figure.py
python summary_figure.py
~~~

## 数据说明

- plan.md 记录事先指定的方案，locked.sha256 固定主方案、数据与训练实现。supplement.md 和 supplement.sha256 记录看过前两个种子的得分后决定的六个补充比较。文件摘要都是本机的完整性记录，无外部公证时间戳。未因阶段性结果更改主检验或训练。
- cases.json 按种子存题。examples 为 48 个训练三元组与首尾相等真值，tests.far 为 16 个新数字题。tests.seen 和 tests.near 是数据生成器的附带产物，本轮未用于评估。batches 的前 11 项是无答案例题索引，后 12 项为监督目标索引。banks 为两个不重叠的测试提示题库，每个题库取末尾 j 条。order 是六个训练条件的执行顺序。
- data 下每个 JSON 是一个种子与一个训练长度。worlds 中两次独立训练按“相等选 B”和“相等选 A”的顺序排列。baseline 是相同条件下未开启适配器的底座分数。pred 和 baseline 都按提示键存储，每行依次为 A logit、B logit、全词表第一名的词元 ID。labels 是 A、B 的词元 ID。tokens 保存出现过的第一名词元的解码。prefixes 存实际输入前缀，包含当前题的 12 词元任务说明，不含当前三元组。键 0 代表没有例题，j_b 表示第 b 个题库的 j 条问号例题，blank_b 是六道下划线例题，text 是六句英文。底座基线及 0、text 不因方向或题库重复推理。probe 是改动可见示例位置后首批分数的最大变化，零条组为零。norm 是打包前的模块增量范数。loss、correct、grads 都按 16 次更新记录。
- trials.csv 存各题评分，rev 为标签方向，train=base 表示底座。无示例和英文条件仅一组输入，bank 记为 0。底座在相同输入上获得的同一份预测会按两种映射分别计分。fits.csv 存 120 次训练概况。banks.csv 先把相反方向配对，clusters.csv 再把题库等权平均。scores.csv 每行是一个训练与查询条件的跨种子汇总，columns.csv 的 train_min 为 0 时只含零条训练组，1 代表所有正长度训练组，2 代表至少两条的训练组。contrasts.csv 只有 ab 的前五行是预设推断，其他为描述，paired.csv 含种子内差值。extra.csv 和 extra_paired.csv 提供补充比较，只有 held_out 的前六项有校正后的 p 值。
- ab 为强制二选一命中率，exact 为最高分词元严格命中正确标签，valid 为第一名是 A 或 B 的比例。question 与 blank 分别统计去掉空白后等于问号和下划线的第一名词元。both 为同题在两套相反标签映射下均答对的百分比。auc 按每个方向分别用 B 减 A 的分数计算，两类题分数平局记 0.5。tie 为二选一平局率。equal_B 和 equal_A 是两种方向单独的准确率。以上数值都以百分数计。margin 是真标签减另一个标签的平均 logit，abs_bias 是每套题上 B 减 A 的平均 logit 差的绝对值再求平均，logloss 是二选一平均对数损失。后缀 lo 和 hi 是按种子配对重采样的 95% 百分位区间端点。
- verify.py 从 JSON 独立检查题目、前缀词元、标签方向、逐题记录、56 组的直接评分以及五个主检验。两种实现分别枚举符号组合、累积整数和的计数。matrix_package.py 用于本机归档，非重算必需。

## 重新训练

需本地 Qwen2.5-7B-Instruct 权重和支持 BF16 的 GPU。使用 ~/ai/models/Qwen2.5-7B-Instruct 下的本地模型。模型权重未随包分发。模型版本和环境见 manifest.json 与 versions.txt。上游来自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见上游 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。本轮自定义了监督适配和注意力掩码。以本机已有的 WSL 环境为例，从 transfer/matrix_exp 运行以下命令到新目录。保留原始结果。中断后在新目录重启 train.py 可跳过已完成的 JSON。不同 GPU 与软件版本可能产生数值差异。

~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/matrix_exp"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md *.sha256 cases.json "$dst/transfer/matrix_exp/"
cd "$dst/transfer/matrix_exp"
pwd
python train.py
python analysis.py --final
python extra.py --final
python verify.py
~~~
