# Fast Weights 关系迁移实验

打开 fw-transfer.md 阅读报告。建议在 WSL 运行以下命令。模型文件未打包，离线复核只依赖 Python 3.12 和 NumPy。先在解压根目录验证校验和，保留 LF 换行。

~~~bash
sha256sum -c SHA256SUMS
cd transfer
python diagnose.py --final
python audit.py --final
python report.py
~~~

前两个脚本分别读取 data 下的原始 JSON，重建 CSV 和配对统计。请按顺序执行。report.py 仅面向此次存档，含检查此次观察值的断言。采用不同软件版本时浮点结果、CSV 字符串和重采样区间可能略有变化。不要用 python -O 禁用断言。

## 查阅数据

- protocol.md、cases.json、dataset.py 是主方案和数据。locked.sha256 是主实验运行前的本地校验记录，无外部时间戳。extra 和 cross 两组方案、题集、校验记录针对主结果出现后的探索，不能与主实验合并。
- data 内有 36 个主实验、18 个 extra 和 6 个 cross 文件。文件内 worlds[0] 和 worlds[1] 分别用正向和反向标签。pred 下每条按 logit A、logit B、全词表最高分 token ID 排列，顺序与对应题集 tests 的 JSON 插入顺序相同。每个分组 16 题。
- data/summary 中 trials 为逐题结果，clusters 为每种子结果，scores 为按种子汇总，fits 为执行细节。tests 是唯一一组主假设检验。diagnostics、exploration 和 order_shortcut 都是探索性分析。exploration 的单侧 p 值未做多重校正。extra_、cross_ 标记两个后续队列。百分数列采用 0 到 100，计数列如 both 是两次标签方向均答对的题对数。
- base 是无示例，init 是零步，random 是错配标签的原版训练，fw 是原版仅快权重，full 是全部示例，retained 是保留示例，cls 是完整会话，long 是增加更新上限，supervised 和 shuffled 分别为仅答案监督和对应错配。三轮不共享适配器。GPU 日志保存在 logs 下。

## 在同一台机器上重新训练和测试

在解压目录的 transfer 下运行。replay.py 需要一个尚不存在的新结果目录，脚本依次执行三组实验，写入该目录，不改存档。加载器从 ~/ai/models/Qwen2.5-7B-Instruct 离线读取原模型，单 GPU 运行。新结果见新目录下 data/summary。不同批量内核可能改变接近平分的输出。

~~~bash
source ~/ai/scripts/env.sh
source ~/.venv/bin/activate
python replay.py "$HOME/ai/outputs/fw-repeat-$(date +%Y%m%d-%H%M%S)"
~~~

本次实际推理分三个进程执行，分别运行 run.py、more.py、cross.py，三者直接运行时均写到 ~/ai/outputs/cls-transfer 并跳过已存在的同名文件。replay.py 为方便使用只加载一次模型。原始本机代码位于 ~/ai/projects/cls7b/transfer。环境版本见 environment.txt，模型版本见 manifest.json，Hybrid CLS-v2 源码及随附基准来自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，许可见上游 [LICENSE](../../../LICENSES/Hybrid-CLS-v2.txt)。
