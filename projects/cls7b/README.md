# 在 Ubuntu 24.04 上复测 Hybrid CLS-v2

使用现有的 ~/ai/scripts/ai-job 启动。模型目录为 ~/ai/models/Qwen2.5-7B-Instruct，结果在 ~/ai/outputs/cls7b，重跑时同名 JSON 会更新。ai-job 将每次运行的日志分开存档。以下任务逐个运行，避免多个模型同时占用显存。

```bash
cd ~/ai
scripts/ai-job start cls7b-run -- python -u projects/cls7b/run7b.py
scripts/ai-job logs cls7b-run
# 上一项退出后，再运行 128K 分块测试
scripts/ai-job start cls7b-long -- python -u projects/cls7b/long.py
scripts/ai-job logs cls7b-long
# 长文测试退出后，可运行 GPU 基准的默认分块大小
scripts/ai-job start cls7b-default -- env PYTORCH_ALLOC_CONF=expandable_segments:True python -u projects/cls7b/run7b.py --test bench --chunk 1024
scripts/ai-job logs cls7b-default
```

- 模型权重来自 Qwen 在 ModelScope 的发布，按 Hugging Face 版本 a09a35458c702b33eeacc393d103063234e8bc28 的 SHA-256 核验。配置和分词器按该版本的 Git blob ID 核验。使用本地 safetensors、BF16、单卡 SDPA。未安装额外依赖。
- 核心代码和基准取自 https://github.com/Symbolia-Assurance/hybrid-cls-v2 ，仓库许可见 [LICENSE](../../LICENSES/Hybrid-CLS-v2.txt)。run7b.py 使用本地加载函数，经 Transformers 直接将权重载入单卡。默认按 256 token 分块。项目 GPU 基准原设定为 1024。基准会在检查未全部通过时返回退出码 1，具体看 JSON 的 gates。
- 代码基准的召回统计取自压缩缓存的字面匹配。中文实验单独用贪心解码生成提货编号。4K、16K 用相同的三个编号，每次完整上下文均从头处理。128K 是分块压缩加查询，比短文多三条自然语言记录，不运行全量注意力对照。测试材料是重复文本和人为插入的信息，不能衡量一般长文理解。
- 出现 escalation_requested 时仍只记录压缩回答，未回查原文。register_bytes 仅计压缩记忆。session_kv_bytes 单独计查询会话的 KV 缓存。cls_peak_GiB 取自 torch.cuda.max_memory_allocated，包含模型，不包含系统桌面和其他进程。预处理分别记录 prefill_s 与 materialize_s。
