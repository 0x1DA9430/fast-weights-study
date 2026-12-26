# What do fast weights learn?

Research archive of independent reproduction and follow-up experiments by **0x1DA9430** with OpenAI Codex. The study used one frozen Qwen2.5-7B-Instruct model and temporary low-rank updates. Symbolia created Hybrid CLS-v2 and its reference benchmark. The local 7B harness, synthetic tasks, supervised modifications, controls and interpretations are the work of this study. Symbolia and Qwen did not author these results.

## Reading the evidence

We first separated retrieval through retained text from the contribution of temporary weights. At 96 records per document the full input yielded 566/576 correct answers. The compressed system and retained text alone each yielded 147/576. The original updates alone always selected A on 3,456 binary decisions across the initial transfer probes. Subsequent mapping results use a **supervised modification** that trains on the A/B answer.

The review re-scored the same questions under opposite label mappings. Across five positive training lengths, two unanswered examples raised paired A/B accuracy from 23.25% to 85.94%. Full-vocabulary paired first-token accuracy fell from 23.25% to 7.38%. Mean ROC-AUC rose from 82.10% to 99.74%. Even using test answers to select the most favorable pair of global thresholds yielded only 68% without examples. This is a retrospective diagnostic.

The last comparison rebuilt only the two-example training condition with the same ten seeds. No saved adapter checkpoints were available. Paired A/B accuracy rose from 26.25% to 94.38% with new combinations of familiar digits. Both mappings had to be correct on the same query. Repeating training items gave 94.06%. Full-vocabulary paired accuracy with new questions was 25.31%. The evidence supports prompt-dependent access to a label distinction. Storage of an abstract rule and reliable transfer to unseen structures remain unresolved.

## Verify and recompute offline

From a clean checkout with Python 3.12 and NumPy (tested with 2.5.5), run

~~~sh
python verify_archive.py
python reproduce.py
~~~

The first command checks the recorded file inventory, digests, original lock dependencies and readable data formats. The second runs the CPU scoring and audit scripts in a temporary copy without the stored CSVs, checks that all 100 tables were regenerated, then compares them with the saved results (numeric tolerance 1e-9). It requires no network, framework, upstream checkout or GPU. Benchmark timings and model predictions are recorded inputs. No model runs are part of these commands.

### Post hoc first-token check

Run `python review/first_tokens.py` to check the two new-question banks C0 and C1. Across 640 individual predictions (10 seeds × 2 banks × 2 mappings × 16 queries), 323 had an incorrect first token. The exact decoded token `' ?'` accounted for 93 errors and `' ?\n'` for 225. The second token includes a newline in the same vocabulary entry. Together they account for 318 of 323 errors. The original `question` metric counts only the first form (93/640, 14.53125%). This descriptive breakdown uses saved predictions and leaves the original scores unchanged.

## Map of the archive

Paths in the first column are relative to `projects/cls7b` unless marked with a leading slash for the repository root.

| Location | Contents |
| --- | --- |
| run7b.py, long.py, /outputs/cls7b | Baseline benchmark and sparse code retrieval up to 128K |
| study.py, extend.py, verify.py, heldout.py, format_probe.py, density.py, /outputs/cls-study | Synthetic Chinese records, selection, layout and timing controls. See summary/queries.csv |
| transfer, /outputs/cls-transfer | Equality, ordering, cue and cross-symbol trials, longer updates and answer supervision |
| transfer/factorial | Objective × cap, original and corrected mask records |
| transfer/context_exp | Update frequency × visibility |
| transfer/window_exp | Training visibility sweep from 0 through 11 |
| transfer/six_info | Six-row information controls |
| transfer/matrix_exp | Unanswered prompts crossed with training lengths |
| /review | Retrospective scoring directly from matrix_exp/trials.csv |
| transfer/rule_switch | Fixed labels and changing positions |
| transfer/shape_holdout | Five withheld equality patterns |
| transfer/four_final | Four digits, 124 competing rules, counterexamples and swap diagnostic |
| transfer/matrix_exp/source_final | Seven sources of test context. See plan.md, per_seed.csv, contrasts.csv, trials.csv and data/ |
| /notes | Stage notes in Chinese. The original stage documents refer to their own standalone packages |

Keep the raw JSON files with their cases and CSVs. Each stage defines its own seed groups, weighting and endpoint. Do not pool trials across stages. In the source comparison the inference unit is the seed. Only new combinations of training digits versus no examples was the planned primary comparison.

## Rights, attribution and scope

See [provenance](PROVENANCE.md), [BibTeX](references.bib) and [the upstream license](LICENSES/Hybrid-CLS-v2.txt). This is a research archive. No blanket reuse license is granted for original contributions. Preserve the full Symbolia notice and MITNC-1.0 terms, including the restrictions in Section 2, for covered material and derivatives. These terms differ from the standard MIT license. No model weights or upstream implementation are included.

Source for the historical runs is provided for inspection. Early scripts assume a disposable Linux workspace under ~/ai, local weights under models, and separately supplied upstream modules. Historical shell launchers depend on an external job runner. GPU runs may overwrite results and are outside the verification procedure. Legacy report templates describe intermediate results. The scripts under historical/exporters are disabled. Other legacy packaging scripts, including finish.py and report/build.py, can collect additional files from a local workspace. Do not use them for redistribution. For this checkout, use the verification, reproduction and first-token commands above. Earlier stage notes refer to separate packages and may give different paths.
