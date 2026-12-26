# 可见历史示例数实验
打开包根目录的 fw-window.md。研究对象为 Qwen2.5-7B-Instruct 在首尾相等任务上的 Fast Weights 监督适配。原版代码及基准来自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。模型版本见 manifest.json，软件版本见 versions.txt，模型权重未打包。

## 离线复核
在解压根目录进入 WSL，保留 LF，Python 3.12 与 NumPy 即可。运行脚本会用 JSON 重建所有 CSV 和 summary.json，检查案例、输入顺序和张量统计记录。
~~~bash
sha256sum -c SHA256SUMS
cd transfer/window_exp
python explore.py --final
python verify.py
~~~
plan.md、cases.json、design.py、train.py 及其依赖的本地校验见 locked.sha256，无外部时间戳。数据生成器位于上一级 dataset.py。package.py 是本机的报告归档程序。使用 Matplotlib 复画时在本目录执行 python figure.py，字体默认为 msyh.ttc，可用环境变量 ZH_FONT 指定自己的中文字体路径。

## 记录含义
- data 文件名的两个数字依次为种子和可见条数 k。batches 记录从 0 起的训练行号，前 11 个是候选上下文，后 12 个为本步目标。每轮从 48 个示例中无放回洗牌，按四批循环配上下文。候选取另一批的前 11 个。k 只开放这 11 个里的末 k 个。测试从第一批 12 个目标的前 11 个中取末 k 个，和首个训练批次的上下文不是同一组。
- worlds 的第一项相等时选 B，第二项相等时选 A。pred 是只留权重时对原题、新组合和全新数字题的预测，依次各 16 行。matched、full 和 frozen 均测全新数字题。matched 给 k 条，full 给 11 条，frozen 使用原始底座给 k 条。数组中的每行依次是 A、B 各自的 logit 和全词表第一名的 token ID。baseline 是无上下文底座核验结果。
- trials 为所有评分条件的逐题记录，包括 k=0、k=11 时相同前向结果的复用。clusters 为按种子和条件汇总。fits 为每次拟合的训练记录。probe 为反转可见提示标签时未适配模型在首批的最大 A/B logit 变化，k=0 时记为 0。程序另对不可见标签翻转做逐值不变断言。
- scores 包含准确率、AUC、全词表准确率、双向命中数量 both、按相等所对应标签拆分的 trueA 与 trueB 等。centered 为原题分数均值去偏后的探索性二选一准确率，平分按半分，只对无提示条件计算。paired 给出同种子下查询方式的差值。所有百分比分数采用 0 到 100，差值为百分点。
- adjacent 是相邻降幅和断点重采样频率，cut=j 对应从 j−1 到 j，excess 是扣除二次拟合后超出的相邻降幅。models 为在全体种子均值上拟合的四种曲线。cv 为逐折预测均方误差，每次完整留出一个种子，切点仅用该折训练数据选择。summary.json 给出主检验与判据。

## 另开目录训练
若重跑请确保本地模型目录为 ~/ai/models/Qwen2.5-7B-Instruct。以下命令以解压后的 transfer/window_exp 为工作目录，输出到新位置，避免覆盖归档。每个文件在两种映射都成功后一次写入，重启会自动跳过已有文件。GPU 和软件版本差异可能带来数值变化。不要加 -O，以保留断言。
~~~bash
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/window_exp"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md locked.sha256 cases.json "$dst/transfer/window_exp/"
cd "$dst/transfer/window_exp"
pwd
python train.py
python explore.py --final
python verify.py
~~~

## 探索性补充
secondary.md 记录在看到前 3 个种子后的补充分析。运行 python explore.py --final 可重算 exploratory.csv 和 exploratory_cv.csv。第一份文件的 0-1、0-11 是前者减后者的百分点差，tail_slope 为可见 1 至 11 条时每增加一条对应的平均百分点变化，1_2-9_11 为低档与高档之差。方向分解里 trueA 代表“首尾相等对应 A”这套映射下的所有测试题，trueB 同理。

图形使用 Matplotlib 和系统中文字体绘制，图形依赖单独置于临时目录，不会改变训练环境。第二幅图的拟合曲线使用全部均值，留出样本预测误差单独记录在 cv.csv。包内报告相对引用两幅图片，可一同解压查阅。
