# LLM confidence estimation on Russian QA

Research for a master's thesis on selecting confidence signals for hallucination detection in native Russian question-answering data, considering detection quality and computational cost.

**Current status (8 December 2026):** the main experiment, official v2 recount and fresh blind matching validation are complete. Abstention threshold calibration, measured inference costs and cross-model and cross-dataset evaluation remain pending.

## Data and experimental setup

| Component | Setting |
|---|---|
| Dataset | [RuBQ 2.0](https://github.com/vladislavneon/RuBQ), 1,920 answerable test questions |
| Model | Qwen2.5-7B-Instruct, NF4 4-bit |
| Generation | One greedy answer and 10 samples per question, maximum 16 new tokens |
| Sampling | Configuration B: T = 0.7, top_k = 0, top_p = 0.95 |
| NLI model | MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7, question + answer input |
| Correctness | Frozen strict v2 matching (`correct_v2`) |
| Evaluation | Greedy answer error as positive class, AUROC, secondary metrics and cost axis |

The three core signals are the sum of greedy token log-probabilities (excluding EOS), self-consistency and semantic entropy. Answer length serves as a baseline. The [analysis plan](docs/protocol/analysis_plan.md) was committed before the main-run AUROC calculation and retains dated amendments and [deviations](results/main/deviations.md).

**Engineering status (30 December 2026):** the original research modules and scientific records are preserved. CPU verification, exact v2 replay and isolated GPU smoke workflows are available. See [verification and limitations](docs/REPRODUCIBILITY.md#engineering-verification).

## Repository structure

```text
├── data/             generations and frozen subsets
├── notebooks/        preserved experimental notebooks
├── src/              package, CLI wrappers and matching tests
├── results/
│   ├── main/         historical v1 outputs and shared NLI input
│   ├── main_v2/      official v2 results
│   └── blind_100/    fresh matching validation
├── docs/             protocols, research reports and guides
├── tests/            CPU tests and integrity inventories
├── AGENTS.md         contribution conventions
└── requirements.txt
```

See the [file map](docs/FILE_MAP.md) for individual files, roles and dependencies.

## Reproducibility

The current results can be inspected directly from the preserved artifacts. The official recount and matching validation use existing generations and do not require model inference.

| Workflow | Entry point | Environment |
|---|---|---|
| CPU integrity | `python -m pytest -q -rxX` | Python 3.13 |
| Exact official v2 replay | [replay CLI](src/replay_v2.py) | CPU, no model weights |
| New generation and NLI | [GPU CLI](src/run_gpu.py) | Linux/CUDA; five-question smoke verified |
| Historical official v2 recount | [Main results v2](notebooks/step_main_results_v2.ipynb) | Kaggle CPU, pinned checkout |
| Fresh matching validation | [Blind-100 evaluation](notebooks/step_match_v2_blind_100_evaluation.ipynb) | Kaggle CPU, pinned checkout |

Detailed instructions, frozen revisions, archived input names and testing limitations are in the [reproducibility guide](docs/REPRODUCIBILITY.md). Keep reproduced outputs separate from published results. The GPU CLI does not evaluate new inference outputs. Historical notebooks are not all runnable against current `main`; consult the guide before executing them.

## Results

### Confidence signals

Official v2 recount on 1,920 questions (6 December 2026):

| Signal | AUROC | 95% CI | Difference from comparator, 95% paired CI |
|---|---:|---|---|
| Sum of log-probabilities | **0.8302** | [0.8119, 0.8481] | Reference |
| Self-consistency | 0.7925 | [0.7731, 0.8115] | −0.0378 [−0.0484, −0.0270] |
| Semantic entropy | 0.8000 | [0.7812, 0.8185] | −0.0303 [−0.0437, −0.0171] |

The paired bootstrap uses 10,000 resamples of questions, seed 20261006 and the pre-specified AUROC margin of 0.03. Both difference intervals lie below zero and cross the non-inferiority boundary of −0.03. **H3 remains not established within ±0.03.**

The recount changes 56 correctness labels relative to v1. Under strict v2, 678 greedy answers are correct and 1,242 are incorrect. Generation records, NLI verdicts and signal definitions are unchanged. See the [v2 report](docs/research/main_results_v2.md), [H3 results](results/main_v2/h3.json), [secondary metrics](results/main_v2/secondary.json), [cost axis](results/main_v2/cost_axis.json) and [sensitivity analysis](results/main_v2/sensitivity.json).

### Matching validation

Fresh blind validation on 100 previously unused questions from the main-run pool (7 December 2026). The primary comparison excludes two uncertain manual labels.

| Rule | Disagreements (95% Wilson CI) | False accepts | False rejects |
|---|---|---:|---:|
| v1 | 10/98 (10.20%, [5.64%, 17.77%]) | 1/55 | 9/43 |
| v2 strict | 6/98 (6.12%, [2.84%, 12.72%]) | 0/55 | 6/43 |
| v2 soft | 6/98 (6.12%, [2.84%, 12.72%]) | 2/55 | 4/43 |

Strict v2 remains the primary rule. Zero observed false accepts does not establish a zero false-accept probability (95% Wilson upper bound: 6.53%). Manual annotation used AI consultation and selective source checks, without viewing automatic labels. No independent second annotator was used. Earlier manual checks are development evidence.

See the [matching specification and validation history](docs/protocol/match_192.md), [validation metrics](results/blind_100/metrics.json) and [prospective annotation guidelines](docs/annotation_guidelines.md).

## Conclusions and limitations

The log-probability comparator has the highest AUROC among the three core signals in this setting. The specified non-inferiority of the sampling signals has not been established. The initial answer-form experiment also produced a negative result under its pre-registered rule; its scope and findings are retained in the [experiment history](docs/EXPERIMENT_HISTORY.md).

The current evidence is limited to one model, one native Russian QA dataset, short-answer prompting with canonical-form examples and the selected sampling configuration. Configuration B was selected outside the pre-registered rule after no candidate passed its threshold. Matching error and the absence of independent second annotation limit the correctness assessment. Measured inference costs, the configuration-A check and generalization to other models and datasets remain open.

## How to read this repository

1. [Analysis plan](docs/protocol/analysis_plan.md): pre-specified analysis and amendments.
2. [Main v2 results](docs/research/main_results_v2.md): current primary evaluation.
3. [Matching specification](docs/protocol/match_192.md): rule development and validation.
4. [Experiment history](docs/EXPERIMENT_HISTORY.md): earlier experiments and the transition from v1 to v2.
5. [File map](docs/FILE_MAP.md) and [reproducibility guide](docs/REPRODUCIBILITY.md): technical navigation.

The original v1 analysis is preserved under the [main-results-v1 tag](https://github.com/EgorCOStylev/rubq-answer-form-check/releases/tag/main-results-v1) and in `results/main/`. It is retained for sensitivity analysis.

## License and attribution

Code: MIT (`LICENSE`). Data in `data/` and `results/` contains questions and answers derived from **RuBQ 2.0** and is distributed under **CC BY-SA 4.0** (`data/LICENSE`).

> Rybin I., Korablinov V., Efimov P., Braslavski P. *RuBQ 2.0: An Innovated Russian Question Answering Dataset.* ESWC 2021. https://github.com/vladislavneon/RuBQ

Model outputs were generated with Qwen2.5-7B-Instruct (Apache 2.0). The NLI model is `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`.
