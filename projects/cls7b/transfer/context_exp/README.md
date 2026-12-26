# 更新频率与上下文消融
解压后先打开 report.md。在解压根目录使用 WSL 和 Python 3.12，离线分析仅需 NumPy。保留源文件 LF 换行。原始项目为 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见上游 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)，模型版本见 manifest.json，软件环境见 versions.txt。
~~~bash
sha256sum -c SHA256SUMS
cd transfer/context_exp
python analysis.py --final
~~~
plan.md 是训练开始前记录的方案，locked.sha256 是本地校验和，无外部时间戳。data 内每个 JSON 对应一个种子。worlds 依次为相等时选 B 和选 A。pred 为无上下文测试，顺序为原题、新组合、新数字，各 16 题。ctx 为带 11 个训练示例的新数字测试。分数数组依次包含 A 和 B 的 logit 及全词表首选词元 ID。batches 使用从 0 开始的示例索引。
trials.csv 为逐题预测，clusters.csv 为按种子的配对结果，scores.csv 为各条件汇总，effects.csv 记录主对比及探索性差值。fits.csv 提供训练及掩码核验指标，directions.csv 为事后标签方向诊断。A/B/C/D 为条件代码，模型输出为 A 或 B。共 4,096 条适配后测试判定，另有 1,024 条底座参照，后者包含跨标签共享的无上下文输出。
## 在本机重新运行训练
使用新的结果目录，保留归档数据。模型从 ~/ai/models/Qwen2.5-7B-Instruct 离线加载，权重未打包。训练脚本会跳过已完成的种子。GPU 重新训练可能存在数值差异。package.py 用于本机任务日志归档，重算无须调用。
~~~bash
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/context_exp"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.sha256 *.md cases.json "$dst/transfer/context_exp/"
cd "$dst/transfer/context_exp"
python train.py
python analysis.py --final
pwd
~~~
