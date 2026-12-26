# 最后一轮无答案上下文来源消融

结果见 results.md。原矩阵中的 k=2 记录和本轮记录分别在 transfer/matrix_exp/data 与 transfer/matrix_exp/source_final/data，均按种子保存。未包含模型权重。所有分析均来自本轮同一批重建的适配器，原矩阵数据只供核查。复算不需要重新训练。

解压后用 Python 3.12 和 NumPy 运行以下命令。首行用于 Linux 文件完整性检查。

~~~bash
sha256sum -c SHA256SUMS
cd transfer/matrix_exp/source_final
python score.py
~~~

- plan.md、final.sha256 保存运行设计与本地摘要。final.py 记录训练流程，prompts.py 生成提示。父目录 cases.json 含题目、两套题库和批次顺序。每份新 JSON 的 rows 为 B/C/D 两套提示（每两行一套），prefixes 为实际 token ID，worlds 中 pred 的三列为 A 和 B 的分数及全词表首选 ID。baseline 只校验未装适配器的底座不变。
- trials.csv 为逐题分数。rev=0 表示首尾相等选 B，rev=1 表示首尾相等选 A。两方向的原始输入相同。每个种子先平均该条件下的提示库，再对种子等权平均。A、E、G 每种子只有一个前缀。B、C、D、F 各两个。
- summary.csv、per_seed.csv 以百分数报告结果。paired 要求相反映射均答对，single 为两方向平均。默认只比较 A 和 B，同分取 A。strict 为双映射均严格胜出。auc 为按映射分别计算的 ROC-AUC，同分算半分。paired_top 与 single_top 检查全词表第一词元。question 是第一词元为问号的比例。
- contrasts.csv 为双映射准确率的种子内差值（百分点）及配对种子重采样区间。仅 C−A 是预先指定的主检验。audit.csv 为重建与旧训练的完整损失曲线匹配数、B 条件逐题原始三元组匹配数、每个种子的秒数和峰值显存字节数。
