# Qwen2.5-7B-Instruct × Hybrid CLS-v2 实验记录

## 复核数字

解压后在含 analysis.py 的目录用 Python 3.10 或以上运行 `python extra.py --final`。这一步只读随包数据，重建 data/summary 下的 CSV，并校验文档、问题、条件和单题抽查数。无需 GPU。脚本覆写同名汇总文件。

- data/doc-*.json 包含各文档原文、每个问题的预测、默认选择器是否保留值及完整配对、回查标志、计时与显存。filter-*.json 为依照原文顺序保留匹配行后的预测。profile-*.json 是 96 条档逐题运行原 API 的结果。heldout-*.json 是带干扰项的六位数字实验。format-*.json 是换行及关闭结构过滤的配对实验。
- scores.csv 按文档档位、条件列出准确率、文档间极值及百分位区间。paired.csv 表示其他条件减默认 CLS 的百分点差及配对胜负。diagnostics.csv 分解丢失与读错。queries.csv 逐题展开全部预测。documents.csv 列出缓存、耗时及各条件正确数。profiles.csv 与 single.csv 为单题验证。linebreaks.csv、density.csv 和 holdout.csv 为追加实验。density.csv 的 rerun 列区分重新推理及原掩码全零时沿用原结果的条件。
- 条件名称 full 为完整上下文，cls 为原选择器和快权重，kept 只用选中的 token，fast 只有快权重，tail 使用和 cls 实际保留量等长的末尾，empty 只给问题，filter 按模板选整句。spans、tokens、both 分别扩大可选片段数、可保留 token 数或同时扩大。片段限额由 24 调至 48，token 限额由 1536 调至 3072。其他参数一致。代码用同一份路由候选及同一次推理时训练得到的权重重新打包。
- 单题计时以 CUDA 同步为界。profiles.csv 的 total 是压缩全过程，prefill 是其中的快权重阶段，route 是路由阶段，select_and_pack 是选取和打包阶段，session 单列。单位为秒，median_ms 为返回一次查询 logits 的中位毫秒数。peak 是 PyTorch 进程在压缩及会话构建期间的显存分配峰值，单位 GiB。documents.csv 的 register、kv、adapters 单位为字节。注意同名字段在各张表的含义。
- 主实验按文档聚类穷举有放回 bootstrap，6 篇时枚举 46656 种有序重抽，4 篇时 256 种，给出 2.5% 和 97.5% 分位数。配对比较始终重抽相同文档索引。每档独立文档只有 4 或 6 篇，区间仅描述该生成器下的变动，不能当作外部数据上的保证。复用种子的不同档位并非独立。查询总数包含重复键，不等于独立样本数。不作显著性或普适容量宣称。

## 重做 GPU 推理

本机目录为 `~/ai/projects/cls7b`，模型为 `~/ai/models/Qwen2.5-7B-Instruct`。WSL 发行版 Ubuntu 24.04，RTX 3090 Ti 24 GB，PyTorch 2.14.1+cu126，Transformers 5.27.1，BF16，SDPA。包内 manifest.json 记录快照，模型权重需另备。已存在的单篇结果会被跳过，独立复现请使用空的输出目录并保留原始数据。

在 WSL 的 ~/ai/projects/cls7b 目录下顺序执行下列命令，若使用压缩包代码，也需按此目录布局并创建输出目录。原始结果和脚本位于本机的不同目录，打包副本中的 data 仅供离线复算。重做后应在没有 data 子目录的源码目录执行分析。

```bash
set -e
source "$HOME/ai/scripts/env.sh"
source "$HOME/.venv/bin/activate"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$HOME/ai/outputs/cls-study"
python study.py
python extend.py
python verify.py
python heldout.py
python format_probe.py
python density.py
python extra.py --final
```

主实验将同一上下文的 KV 预计算后按批复制，使用与项目相同的选中 token 和解包后适配器。此机 Transformers 路径保留原生 DynamicCache。为避免复制长缓存时显存不足，16K 完整原文每批 2 题，其余最多 8 题。profile 独立重新压缩并直接调用 engine.query。单题与批量的浮点计算顺序可能不同，详见 single.csv。实际查询未用回查结果替换任何预测。代码库的回查标志与是否真的读取了全文是两回事。

项目来源为 [Hybrid CLS-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2)，许可见 [LICENSE](../../LICENSES/Hybrid-CLS-v2.txt)。研究脚本使用同一版本的源码副本，未改动上游源码文件。format_probe.py 最后一组仅在进程内关闭结构噪声掩码。具体假设、主实验和追加实验划分见 protocol.md。

## 附加实验记录

记录转为整段时，只有正文换行变化，仍有 16384 个 token。format_probe.py 在进程内替换结构噪声检测函数，以检验原始排版及合并排版各自的无过滤条件。运行完该脚本后进程退出，替换不写回包源码。density.py 独立重做 4K 低密度两档。表中结构过滤指 router.py 中按行识别疑似压缩代码和连续哈希的函数，不是关闭所有噪声分类。

主实验默认组的批量实现直接用选中 token 重建 KV，按项目的方式应用解包后的快权重。精度及设备同上。逐篇首问已和原版接口对比。profile 检验的计时和准确率使用原版单题接口。独立六位数测试为无候选贪心解码，遇到终止标记停止计分，最多观察七个 token，第七个 token 后仍未结束按错答计。
