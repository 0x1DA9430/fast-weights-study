# 六条上下文中的任务信息实验

解压后打开根目录的 fw-six.md，主图为 fw-six.png。所有表和统计可仅用 Python 3.12 与 NumPy 从 data 下的 JSON 重算。以下命令从解压后的根目录在 WSL 中执行。请保留 LF 换行。
~~~bash
sha256sum -c SHA256SUMS
cd transfer/six_info
python analysis.py --final
python probes.py --final
python verify.py
~~~
- plan.md 是训练开始前的本地方案，locked.sha256 为方案、数据、训练实现和依赖的本地校验，无外部公证时间戳。supplementary.md 说明看到前两个种子后决定单列的诊断。
- cases.json 的 examples 每行为题目和原始类别。正类为首尾相等，第一套映射为正类 B、负类 A，第二套反过来。batches 中前 6 个行号是提示，后 12 个为监督目标。行号从零开始。revealed 和 noise 的前 16 项对应训练步，最后一项为查问时的匹配条件。D 和 E 组的提示不随目标映射翻转。E 映射为中间数字奇偶位与种子奇偶位异或。query_support 是测试时加入的六条训练行。
- data 文件名由种子和组别构成。worlds 按两种标签映射顺序排列。每个 pred 依次是无提示原题、新组合、新数字的结果，各 16 行。good、bad、matched、frozen 都是同一批新数字题，分别给正确提示、相反提示、与训练匹配的提示、原始底座加匹配提示。matched 的 F 无提示，A 复用 good。每行是 A 和 B 的 logit、全词表 top-1 token ID。shown 是 16 批提示标签，0/1/2 分别是 A、B 和问号，F 的标签全部被注意力掩码挡住。baseline 为无提示的原始底座。probe 是改变可见提示标签后首批预测最大分差，F 应为 0。训练过程也断言改变待预测题的目标标签不影响任何预测。
- trials 为逐题评分记录，clusters 为按种子汇总，scores 为按条件汇总，fits 为训练统计，contrasts 包含配对比较。只有前五项计算双侧精确 p 并以 Holm 校正。switches 记录同一临时权重在正确与相反提示之间切换时的行为，patterns 与 pattern_summary 是补充诊断。accuracy、exact、auc、trueA、trueB 等采用百分数。both 为两次标签方向都对的题对数。centered 是用 16 道原题的平均 A/B 分差去偏后重评分，平分给半分。pattern_summary 中 support 是正确减反向提示的准确率，mapping 是同时对两个提示方向取平均后改用相反适配器导致的标签响应差，bare_gain 是匹配提示减无提示的准确率，差值均为百分点。
- verify.py 根据独立评分逻辑检查全部均值，使用离散和分布重算主检验。绘制图片另需 Matplotlib 和中文字体，执行 python figure.py，默认使用 msyh.ttc，可用 ZH_FONT 指定其他中文字体。package.py 仅为本机归档程序。
## 本机另存训练结果
需要本地 Qwen2.5-7B-Instruct 文件，模型路径为 ~/ai/models/Qwen2.5-7B-Instruct。模型权重未打包。模型版本见根目录 manifest.json，环境见 versions.txt。上游代码出处为 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见 [LICENSE](../../../../LICENSES/Hybrid-CLS-v2.txt)。以下从解压后的 transfer/six_info 启动，使用单独目录以保留存档。训练脚本按种子、组别自动跳过已完成数据，不同软硬件条件可能导致数值差异。
~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
dst=$(mktemp -d)
cp -r ../../hybrid_cls_v2 ../../benchmarks ../../run7b.py "$dst/"
mkdir -p "$dst/transfer/six_info"
cp ../dataset.py ../run.py "$dst/transfer/"
cp *.py *.md *.sha256 cases.json "$dst/transfer/six_info/"
cd "$dst/transfer/six_info"
pwd
python train.py
python analysis.py --final
python probes.py --final
python verify.py
~~~
