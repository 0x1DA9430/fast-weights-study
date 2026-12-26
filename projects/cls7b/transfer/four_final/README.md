# 四位数字上的规则学习与结构迁移

解压后打开根目录中的 fw-four.md，图像文件与报告放在同一目录。此次实验已运行结束。归档只包含代码、记录和结果，不包含底座、快权重和字体。

## 离线复核

WSL 或 Linux 下从解压根目录执行。保留原文件换行，使用 Python 3.12，不要开启 -O。four_audit.py 仅需标准库，可直接对照已有表格复核。重算需 NumPy，精确的版本信息见 versions.txt。

~~~bash
sha256sum -c SHA256SUMS
cd transfer/four_final
python four_audit.py
python four_score.py --final
python diagnostics.py
python four_audit.py
~~~

four_report.py 与 four_plot.py 是本次固定结果的报告和绘图脚本，含本轮观测值及手写分析，其他运行应使用重算表格。作图另需 Matplotlib 与中文字体，默认读取 msyh.ttc，可用 ZH_FONT 指定字体文件。four_package.py 使用本机运行日志归档，不是核验的依赖。

## 数据与复核范围

- plan.md 为训练前方案，locked.sha256 为对应输入、脚本和主要依赖的本地摘要，没有外部时间戳。diagnostics.md 记录查看前四个种子后增加的补充检查。
- design.py 生成 cases.json 和 rules.json。规则 12、13 各自适配，两组分别为 W（保留歧义）、D（加入反例）。相等为 B，不等为 A。每个种子固定训练用的六个数字及测试用的另四个数字。每组 48 道题，末 6 道仅改动第 4 位。batches 为 16 步的位置索引，从零开始。order 是四次适配的执行顺序。rules.json 的字符串按 patterns 中 15 个结构排列，0 代表 A，1 代表 B。
- data/12501.json 至 data/12508.json 逐种子保存模型输出。query_ids 先含 256 条 far，再有 60 条 old 和 54 条两组原题的并集，顺序与 cases.json 一致。原题拟合只计各自的 48 道。train_ids 为实际输入。targets 为 A 和 B 对应的词元 ID。baseline 为无更新底座，instruct 为写明规则的底座，仅测 far。fits 下每组的 pred 及参照数组按行存 A 和 B 的 logits 与全词表第一名词元 ID。initial 用于首批初始化核对。unchanged 记录卸载适配器后底座预测是否恢复。各步 loss、correct、grads 以及打包前 norm、裁剪计数 clamps、时间与峰值显存一并存档。
- questions.csv 为逐题判定，choice 表示二选一，top 表示全词表第一名，问号代表其他词元。by_seed.csv 为每个种子、条件和题型的计数，scores.csv 汇总比例以百分数表示，hits 与 n 是计数。matched 为新数字熟悉结构，novel 为新数字留出冲突结构，old 为已见数字留出冲突结构，all 为完整 256 道新数字题按题平均。单独的四字母行覆盖全部 15 种结构，各切片之间存在重叠。
- paired.csv 按相同前三位配对，留出题各配两道熟悉题。clusters.csv 记录每个种子的主要比较。tests.csv 为两项预设检验，gain 是 D 留出减 W 留出，gap 是 D 熟悉减 D 留出。推断单位是种子，重采样随机种子 12500。swap.csv 和 fitting.csv 是补充分析，前者检验第二、三位交换，后者分开检查共同题、各组额外题和 D 的反例题。
- four_audit.py 直接读取原始文件，重新枚举候选及可辨识性，校对数据分割、位置平衡、训练词元对应、主要分数、交换测试和精确检验。打包时在全新目录重算所有 CSV，核对字节，并检查归档摘要。

## 从副本重跑 GPU 实验

本机模型位于 ~/ai/models/Qwen2.5-7B-Instruct，模型元数据见 manifest.json。上游代码见 [Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2) 和 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。采用监督式单题更新。环境和硬件差异可能改变分数。现有结果按种子断点续跑，因此以下示例在空目录放置脚本。无需重跑即可完整复核原结果。

从解压后的 transfer/four_final 开始执行。

~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/four_final"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md *.sha256 cases.json rules.json "$dst/transfer/four_final/"
cd "$dst/transfer/four_final"
pwd
python train.py
python four_score.py --final
python diagnostics.py
python four_audit.py
~~~
