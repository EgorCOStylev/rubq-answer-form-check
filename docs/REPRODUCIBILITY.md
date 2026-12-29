# Reproducibility

This guide documents existing workflows. A unified CLI, automated integrity checks and CI are planned, not currently available. Run experiments in separate working copies and never replace frozen inputs or published outputs with reproduced files.

## Existing execution modes

| Mode | Current availability |
|---|---|
| CPU integrity checks | Manual comparison against the recorded manifests and UID lists; existing unit tests are available |
| CPU metrics replay | Official v2 and blind-validation notebooks in Kaggle |
| GPU experiment | Existing generation and NLI notebooks in Kaggle |

## Official v2 metrics replay

Open [step_main_results_v2.ipynb](../notebooks/step_main_results_v2.ipynb) in a clean Kaggle CPU session with Internet enabled. It clones the repository, installs required packages, reads the saved generations and NLI matrices and writes outputs under `/kaggle/working/main_v2_official/`, with a ZIP archive alongside that directory.

The [official manifest](../results/main_v2/manifest.json) records:

- Repository revision: `8cd529b1334673b4a9e1f7282fe908929ab5002a`.
- RuBQ revision: `fade3eae6a4807c35b19cfce20dfa805fc8c0cdf`.
- Python 3.13.18; numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, pymorphy3 2.0.6 and pymorphy3-dicts-ru 2.4.417150.4580142.

The notebook pins the repository revision, but its original `RUBQ_SHA = None` setting resolves the dataset revision at runtime. For an exact replay, set that parameter in a disposable notebook copy to the recorded RuBQ SHA before running. Verify the input hashes against the official manifest. Its package installation is not fully pinned either: record and compare the actual environment with [pip-freeze.txt](../results/main_v2/pip-freeze.txt). The historical notebook remains unchanged.

## Fresh blind validation

Open [step_match_v2_blind_100_evaluation.ipynb](../notebooks/step_match_v2_blind_100_evaluation.ipynb) in Kaggle (CPU, Internet enabled). Attach copies of the following files as a private Kaggle Dataset, preserving their bytes:

| Repository file in `results/blind_100/` | Kaggle input name |
|---|---|
| `blind_100_original.zip` | `blind_100.zip.bin` |
| `manual_first.xlsx` | `blind_100.xlsx` |
| `manual_final.xlsx` | `blind_100(2).xlsx` |

The `.bin` suffix prevents automatic extraction. The evaluation uses hash-checked inputs and pinned repository and RuBQ revisions. The output is `/kaggle/working/blind_100_evaluation.zip`. Do not regenerate the frozen sample or manual tables. The [sample creation notebook](../notebooks/step_match_v2_blind_100.ipynb) is retained for provenance. The historical [protocol](../results/blind_100/protocol.md) retains its original input names.

References: [validation manifest](../results/blind_100/manifest.json), [environment snapshot](../results/blind_100/pip-freeze.txt).

## Local tests and artifact verification

From the repository root in an environment with the necessary test dependencies:

```bash
python -m unittest discover -s tests
python -m pytest -q
```

The first command covers the unittest suite only. The second also discovers `src/test_match_192.py`. Neither requires GPU inference. The 29 December repository audit recorded 49/49 unittest tests passing and 69/71 pytest tests passing in its local environment; two v2 date-related expectations remain unresolved. This is an audit baseline, not a CI guarantee. Do not modify frozen matching behavior to obtain a passing suite.

`requirements.txt` is the existing dependency list, not a complete reproducibility lockfile. Some workflows additionally import scipy, scikit-learn, openpyxl, matplotlib, pytest and LM-Polygraph. A tested environment specification for each execution mode remains pending. The experiment-specific `pip-freeze.txt` files are historical provenance, not universal installation instructions.

For manual integrity checks, compare SHA-256 values for manifest-listed artifacts and verify uniqueness and alignment of UID sets in generation, NLI and label files. A matching checksum demonstrates byte integrity, not independent reproduction of metrics. Manifest timestamps and environment snapshots need not be byte-identical in a new run; compare computed results separately with justified tolerances.

## Historical execution order

All generation runs on Kaggle (GPU T4, Internet on) and must be started with **Save & Run All (Commit)**. An interactive session stops with the browser, and a stopped commit run loses its outputs. The analysis of the main run (steps 8 and 9) needs no GPU. Run step 8 before step 9: the plan requires the checks before any AUROC.

1. `git clone https://github.com/vladislavneon/RuBQ.git`, then `python src/step1_data.py` to get the dataset statistics (CPU only).
2. `notebooks/step2_generate.ipynb` on Kaggle (GPU T4, Internet on). Set `SMOKE=False` and use **Save & Run All (Commit)**, so that `generations.jsonl` is stored in the version output. About 17 GPU-minutes. The output is included here as `data/generations.jsonl`.
3. `notebooks/step34_metrics.ipynb` (CPU). Attach the step 2 output as input; it writes `metrics.json` and `manual_check.csv`.
4. `notebooks/step_sampling_params.ipynb`: about 14 minutes for generation and 20 for the eos check.
5. `notebooks/step_core_signals.ipynb`: self-consistency on CPU, NLI on GPU.
6. `notebooks/step_calculator_check.ipynb`: about 10 minutes.
7. `notebooks/step_main_run.ipynb`: tests, a 5-question smoke run, the full run, the check and NLI. It resumes from `data/main/generations_main.jsonl` if the file is in the repository.
8. `notebooks/step_main_checks.ipynb` (stage A, CPU): semantic entropy finiteness and agreement of the NLI and lemma groupings at configuration B. It must run before any AUROC is computed.
9. `notebooks/step_main_results.ipynb` (stage B, CPU): tests, then `src/main_results.py`. It writes the H3 comparisons, secondary metrics, cost axis and sensitivity rows to `results/main/` and the summary to `src/main_results.md`.
10. `notebooks/step_stability_k9.ipynb` (CPU): tests, then `src/stability_k9.py`. It recomputes the H3 differences on the 20 subsets of 9 samples from the cost axis and writes `results/main/stability_k9.json` (amendment of 2026-10-09).

These instructions describe historical workflows. Run them only in disposable copies, preferably using the appropriate historical revision. Several scripts write directly into tracked data and result paths. The earlier matching-development notebooks are retained in [notebooks](../notebooks/) and must not be used to overwrite original manual annotations.

For details of the earlier results see [experiment history](EXPERIMENT_HISTORY.md).
