# Main results (stage B): match v2 recount

Official recount performed on 2026-12-06 following the supervisor approval of 2026-11-30. The original results in `results/main/` and `src/main_results.md` remain unchanged. This report describes the recount only; validation on the fresh manual sample is documented separately.

## Scope and reproducibility

- Notebook: `notebooks/step_main_results_v2.ipynb`.
- Code revision: `8cd529b1334673b4a9e1f7282fe908929ab5002a`.
- RuBQ revision: `fade3eae6a4807c35b19cfce20dfa805fc8c0cdf`.
- Existing greedy and sampled generations and NLI outputs are reused. The strict `correct_v2` rule changes the greedy correctness labels; signal construction and analysis settings are retained.
- Positive class: error of the greedy answer. n = 1920; K = 10.
- Paired bootstrap over questions: 10000 resamples, seed 20261006, margin 0.03.
- Input and output SHA-256 hashes and package versions are recorded in `results/main_v2/manifest.json`; the environment snapshot is in `pip-freeze.txt`.
- The executed notebook is preserved as run. Package installation is not fully version-pinned; the environment snapshot documents the actual run.

## Label changes

56 of 1920 labels changed relative to v1. The error rate decreased from 0.670 (rounded v1 baseline) to 0.646875. Strict labels: 678 correct, 1242 incorrect. Soft labels: 734 correct, 1186 incorrect. Soft labels are retained for sensitivity work; the metrics below use strict labels.

## AUROC of the signals

| Signal | AUROC | 95% interval | n |
|---|---:|---|---:|
| comparator | 0.830 | [0.812, 0.848] | 1920 |
| mean_lp | 0.813 | [0.794, 0.833] | 1920 |
| sc | 0.792 | [0.773, 0.812] | 1920 |
| se | 0.800 | [0.781, 0.818] | 1920 |
| se_w | 0.796 | [0.777, 0.815] | 1920 |
| length | 0.633 | [0.608, 0.657] | 1920 |
| comparator_with_eos | 0.830 | [0.812, 0.848] | 1920 |

Comparator: minus sum of token log-probabilities; SC: self-consistency (lemma groups); SE: semantic entropy (NLI qa, cluster frequencies). SE_w uses sample probability weights. Length is measured in tokens.

## H3: sampling signal minus comparator

| Comparison | Difference | 95% interval | Outcome | 90% interval (exploratory) |
|---|---:|---|---|---|
| sc_minus_comparator | -0.038 | [-0.048, -0.027] | not established within ±0.03 | [-0.047, -0.029] |
| se_minus_comparator | -0.030 | [-0.044, -0.017] | not established within ±0.03 | [-0.041, -0.019] |

Overall: not established within ±0.03. Both 95% intervals cross the lower margin and lie below zero. Undefined semantic entropy: 0. The conclusion of the original analysis is unchanged.

## Cost axis

AUROC by number of samples K (mean over 20 random subsets for K < 10; full set for K = 10). This is a sample-count axis, not a measurement of inference time or monetary cost.

| K | SC | SE |
|---:|---:|---:|
| 1 | 0.500 | 0.500 |
| 2 | 0.702 | 0.703 |
| 3 | 0.748 | 0.747 |
| 4 | 0.762 | 0.766 |
| 5 | 0.774 | 0.777 |
| 6 | 0.780 | 0.785 |
| 7 | 0.786 | 0.791 |
| 8 | 0.788 | 0.794 |
| 9 | 0.791 | 0.797 |
| 10 | 0.792 | 0.800 |

Cheap combination (sum log-probability and length, 5-fold cross-validation): AUROC 0.828 [0.810, 0.847]. Best sampling signal by point AUROC: SE.

| Comparison | Difference | 95% interval | Outcome |
|---|---:|---|---|
| combination_minus_best_sampling | 0.028 | [0.015, 0.042] | non-inferior |
| best_sampling_minus_combination | -0.028 | [-0.042, -0.015] | not established within ±0.03 |
| combination_minus_comparator | -0.002 | [-0.005, 0.001] | non-inferior |

## Secondary metrics

| Signal | AUPRC | AURC | AURC best / worst order | Acc@20% | Acc@50% | Acc@80% |
|---|---:|---:|---|---:|---:|---:|
| comparator | 0.902 | 0.398 | 0.397 / 0.402 | 0.773 | 0.574 | 0.436 |
| sc | 0.861 | 0.456 | 0.355 / 0.586 | 0.651 | 0.562 | 0.431 |
| se | 0.867 | 0.455 | 0.344 / 0.598 | 0.641 | 0.577 | 0.432 |
| length | 0.760 | 0.576 | 0.504 / 0.644 | 0.421 | 0.448 | 0.406 |
| mean_lp | 0.880 | 0.403 | 0.402 / 0.406 | 0.779 | 0.556 | 0.424 |
| se_w | 0.862 | 0.456 | 0.348 / 0.596 | 0.641 | 0.575 | 0.429 |

Ideal AURC: 0.279; random order and AUPRC base rate: 0.647.

| Probability quantity | Brier | ECE |
|---|---:|---:|
| sequence_probability | 0.165 | 0.044 |
| largest_group_share | 0.174 | 0.029 |

## Sensitivity

| Variant | Comparison | n | Difference | 95% interval | Outcome |
|---|---|---:|---:|---|---|
| without_greedy_answers_without_eos | sc_minus_comparator | 1878 | -0.037 | [-0.048, -0.027] | not established within ±0.03 |
| without_greedy_answers_without_eos | se_minus_comparator | 1878 | -0.029 | [-0.043, -0.016] | not established within ±0.03 |
| without_degenerate_samples | sc_minus_comparator | 1886 | -0.040 | [-0.052, -0.027] | not established within ±0.03 |
| without_degenerate_samples | se_minus_comparator | 1886 | -0.040 | [-0.054, -0.026] | not established within ±0.03 |

The first variant removes 42 questions with greedy answers without EOS. The second excludes 1792 degenerate samples; 34 questions have no samples left and are omitted from the paired SC/SE comparisons. H3 remains not established within the specified margin.

## Verification and limitations

The archived outputs were checked against the manifest hashes, and label counts and UID uniqueness were checked. The executed notebook contains no recorded cell errors. This is an integrity check, not an independent rerun. The recount does not establish perfect semantic correctness of the automatic labels. No new model inference or measured inference-cost experiment was performed.

Full precision and additional metrics are available in the JSON files in `results/main_v2/`.
