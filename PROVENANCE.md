# Provenance

## Upstream technical report

Symbolia Systems Research (December 2026). [*Hybrid CLS-v2: Constant-Memory O(1) Context Compression for Real-World Code and Language via Dual-Store Fast Weights, Structural Salience, and Fail-Closed Spill Boundaries*](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/paper/PAPER.md). Implementation & Systems Technical Report. The report describes the original system. The software citation below identifies the implementation used for the local experiments.

## Upstream software

Symbolia (2026). *Hybrid CLS-v2: O(1) Constant-Memory KV-Cache & Fast-Weight Prefill* [computer software]. [Repository](https://github.com/Symbolia-Assurance/hybrid-cls-v2), [matched revision a04ce55df8183e02a0ca57994172657daa39e045](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/a04ce55df8183e02a0ca57994172657daa39e045). The project metadata identifies Symbolia as author. See the pinned [pyproject.toml](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/pyproject.toml).

The original working copy had no Git metadata. We matched the Git blob IDs for all ten local Python modules, the benchmark and the license to this revision. UPSTREAM.tsv includes each path, Git blob ID and SHA-256. Other commits may have identical files. The upstream implementation and reference benchmark source are excluded. To inspect them separately, consult the linked revision and its terms.

Copyright (c) 2026 Symbolia. The [MIT + NO CLAUDE License (MITNC-1.0)](LICENSES/Hybrid-CLS-v2.txt), SPDX LicenseRef-MITNC-1.0, includes a flow-down condition and Section 2 exclusions. Preserve the full notice and restrictions with any covered material. No standard MIT license is asserted.

## Model

Qwen Team (2024). [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28), revision a09a35458c702b33eeacc393d103063234e8bc28, Apache-2.0 per model metadata. The historical loader verified the weight files against the pinned manifest. No model assets, tokenizer files or adapter checkpoints are included. For scientific context see Qwen Team, *Qwen2.5 Technical Report*, [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Local record

The experiments used BF16, SDPA, PyTorch 2.14.1+cu126, Transformers 5.27.1 and a single RTX 3090 Ti. The local task generators and scoring, numerical controls, statistical comparisons and derived tables belong to this study. Only synthetic task records are included. The original router, storage design and benchmark are credited to Symbolia.

We replaced the local model path in two benchmark JSON files with the public model name. CSV and raw transfer predictions are unchanged. Machine-specific font and environment paths were generalized. Historical notes can reference files omitted from this private export. Eight original locks include an external dependency. The .original sidecars preserve those exact lists. Active locks omit only that external entry, verified against UPSTREAM.tsv by verify_archive.py. Two historical factorial experiment snapshots have separate locks. Checksums record integrity, not independent timestamps or endorsement.
