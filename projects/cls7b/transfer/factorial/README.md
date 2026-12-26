# 复核和复跑
压缩包根目录的 report.md 是结果报告。transfer/factorial 是本次实验。原始项目代码来自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见上游 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。模型版本见 manifest.json，模型文件单独存放在 ~/ai/models/Qwen2.5-7B-Instruct。软件版本见 versions.txt。
## 从预测重新计算
将压缩包解压到新目录，使用 WSL，Python 3.12 + NumPy 即可。以下命令从解压根目录执行，校验时请保留原始 LF 换行。
~~~bash
sha256sum -c SHA256SUMS
cd transfer/factorial
python analysis.py --final
~~~
脚本会对原始数据、方案和训练代码做校验，并重新生成五个 CSV。trials 为逐题 A/B 分数和全词表首选 token，clusters 为按种子结果，scores 为准确率和诊断，effects 为配对差，fits 为拟合记录。trials 的 l 与 r 对应 A 和 B 的 logit。JSON 内各世界按原题、新组合、新数字的次序各 16 道，原始数组元素顺序为 A 分数、B 分数、全词表首选 ID。C/D 指实验条件，输出标签始终为 A/B。
## GPU 复跑
在 transfer/factorial 下执行，下面使用全新的临时目录，保留存档。脚本按文件名跳过已有结果。先前的仿真实验结果不会作为输入。不同硬件或软件版本可能造成数值差异。
~~~bash
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/factorial"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.sha256 *.txt *.md cases.json "$dst/transfer/factorial/"
cd "$dst/transfer/factorial"
python experiment.py independent
python experiment.py original
python analysis.py --final
pwd
~~~
locked.sha256 记录了首版，experiment.py 的原始内容归档为 original_setup.txt，fixed.sha256 记录修复标签选择后的脚本 corrected_mask.txt，stock.sha256 记录正式调用原版的 experiment.py。second.sha256 是独立行分支。原版脚本在内存中复制原项目的 prefill 并修改目标、学习率重放和范数开关，不落盘修改上游文件。日志 ablate-main 为被断言中止的首轮，ablate-ind 为独立行，ablate-ref 为修复标签后权重逐位比对中止的预检，ablate-stock 为正式分块对照。原版 A 不采集 loss，fits 中相应值留空。package.py 是本机从任务日志打包的工具，复核和复跑无需调用它。
