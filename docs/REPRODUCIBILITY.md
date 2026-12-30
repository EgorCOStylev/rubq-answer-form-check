# Reproducibility

This guide documents existing workflows. CPU integrity checks and a GitHub Actions workflow are defined below. The standalone CPU replay has passed its separate Kaggle acceptance run. The isolated GPU CLI has passed its separate Kaggle T4 acceptance run. Run experiments in separate working copies and never replace frozen inputs or published outputs with reproduced files.

## Execution modes

| Mode | Current availability |
|---|---|
| CPU integrity checks | Automated CPU tests, frozen-file hashes, manifest checks and UID/schema validation |
| CPU metrics replay | Verified standalone v2 CLI; official v2 and blind-validation notebooks in Kaggle |
| GPU experiment | Verified five-question generation/QA-NLI CLI; full-scale run untested |

## Official v2 metrics replay

Open [step_main_results_v2.ipynb](../notebooks/step_main_results_v2.ipynb) in a clean Kaggle CPU session with Internet enabled. It clones the repository, installs required packages, reads the saved generations and NLI matrices and writes outputs under `/kaggle/working/main_v2_official/`, with a ZIP archive alongside that directory.

The [official manifest](../results/main_v2/manifest.json) records:

- Repository revision: `8cd529b1334673b4a9e1f7282fe908929ab5002a`.
- RuBQ revision: `fade3eae6a4807c35b19cfce20dfa805fc8c0cdf`.
- Python 3.13.18; numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, pymorphy3 2.0.6 and pymorphy3-dicts-ru 2.4.417150.4580142.

The notebook pins the repository revision, but its original `RUBQ_SHA = None` setting resolves the dataset revision at runtime. For an exact replay, set that parameter in a disposable notebook copy to the recorded RuBQ SHA before running. Verify the input hashes against the official manifest. Its package installation is not fully pinned either: record and compare the actual environment with [pip-freeze.txt](../results/main_v2/pip-freeze.txt). The historical notebook remains unchanged.

## Standalone CPU replay (v2)

The temporary control notebook on 29 December 2026 reproduced all five official output files byte for byte in Kaggle CPU. The standalone entry point extracts the same orchestration and calls the existing frozen modules. The separate Kaggle CLI acceptance on 29 December 2026 returned code 0, preserved protected inputs and reproduced the same five output files byte for byte.

Use Python 3.13 in a fresh virtual environment. From the repository root:

```bash
python -m venv ../rubq-replay-env
# Activate the environment using the command appropriate to your shell.
python -m pip install -r requirements-replay.txt
python -m pip check
git clone https://github.com/vladislavneon/RuBQ.git ../rubq-replay-data
git -C ../rubq-replay-data checkout --detach fade3eae6a4807c35b19cfce20dfa805fc8c0cdf
python src/replay_v2.py --rubq-json ../rubq-replay-data/RuBQ_2.0/RuBQ_2.0_test.json --output ../rubq-replay-output
```

The output directory must be new and outside the repository. The command checks the source, dataset and official artifact hashes, package versions and UID alignment before or during computation. It returns nonzero on any byte mismatch of the five official outputs. No numerical tolerance is used for acceptance. The diagnostic signals have no historical per-UID reference. The manifest records the actual checkout and environment; the dataset is verified by its official content hash. No model weights are required. The CPU control and CLI runs each took approximately eight to nine minutes. The GitHub Actions job tests integrity and CLI guard logic; it does not perform the full numerical replay.

## Isolated GPU generation and NLI

The temporary Kaggle T4 smoke run verified the original generation and QA-NLI scripts on five questions, including timeout exits, partial-record resume, no-op reuse and frozen-file checks. Its 14 recorded checks completed successfully. The [GPU CLI](../src/run_gpu.py) extracts the orchestration. Its separate Kaggle T4 acceptance run on 29 December 2026 (UTC) completed successfully: five questions, five greedy answers, 50 sampled answers and five QA-NLI matrices. Both stages produced one record before a time-budget exit and resumed to five records; a completed rerun skipped model loading. All 16 recorded report entries met their expected values, including the two partial counts of one. The CLI does not change the matching rule, prompts, sampling parameters or statistical analysis.

Use Linux with a CUDA-enabled PyTorch build (the smoke run used Python 3.13.16, Tesla T4 and PyTorch 2.11.0+cu130). Use the platform CUDA/PyTorch installation and install the other observed direct dependencies from [requirements-gpu.txt](../requirements-gpu.txt) in a dedicated environment. Avoid installing GPU requirements in the CPU test or replay environment. These are observed direct package versions, not a fully locked historical environment.

From the repository root, with the hash-verified RuBQ file outside the repository:

```bash
python -m pip install -r requirements-gpu.txt
python -m pip check
git clone https://github.com/vladislavneon/RuBQ.git ../rubq-gpu-data
git -C ../rubq-gpu-data checkout --detach fade3eae6a4807c35b19cfce20dfa805fc8c0cdf
python src/run_gpu.py --rubq-json ../rubq-gpu-data/RuBQ_2.0/RuBQ_2.0_test.json --output ../gpu-smoke --limit 5
```

The default limit is five questions. For a separately approved full inference run, use `--limit 0` and a new output directory. Set `--generation-seconds` and `--nli-seconds` to adjust the original stage time budgets (defaults: 10800 and 2400 seconds). The budgets are checked between questions, not hard process deadlines; model loading and the original generation warm-up are outside these budgets.

The CLI copies seven hash-verified existing Python modules and the original prompt reference into a new external run directory. It passes explicit model revisions to the original loaders through an isolated adapter. The pins are those observed in the smoke run, not verified historical weight revisions:

- Qwen/Qwen2.5-7B-Instruct: `a09a35458c702b33eeacc393d103063234e8bc28`.
- MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7: `b5113eb38ab63efdd7f280f8c144ea8b13f978ce`.

`--cache-dir` optionally selects an external Hugging Face cache. By default it is a sibling `.rubq-hf-cache` directory, separate from the run, repository and dataset checkout. On hosted GPU platforms keep downloaded model weights out of the result archive. Use only a trusted cache. The run contains:

| Path | Contents |
|---|---|
| `manifest.json` | Dataset hash and reference revision, model pins, source and wrapper hashes, UID selection, configuration, checkout provenance and environment |
| `pip-freeze.txt` | Actual dependency snapshot, checked on resume |
| `status.json` | Stage and output-prefix hashes for restart verification |
| `data/main/generations_main[_smoke].jsonl` | Newly generated answers and token-level scores (actual smoke filename is `generations_main_smoke.jsonl`) |
| `data/main/errors.jsonl` | Generation errors, if any |
| `results/nli_[smoke_]qa.jsonl` | Newly generated QA-NLI matrices (`nli_smoke_qa.jsonl` for smoke) |
| `logs/` | Separate subprocess logs |
| `src/`, `launch_pinned.py` | Verified copies of the inference modules and revision adapter |

Exit code 0 indicates a complete generation and NLI run; code 2 indicates an incomplete stage (time limit or generation errors); code 1 indicates a rejected or failed run. To resume, rerun the same command with the same output directory. The time budgets may change, but the selected questions, source hashes, checkout, model revisions and environment must match. Completed stages are skipped without model loading. A Linux file lock prevents concurrent CLI processes in one run, including while its inference child still owns the inherited lock. Output prefix hashes and UID/schema checks reject changed or duplicate records. A malformed final JSONL line is rejected rather than silently repaired. Do not edit the manifest/checkpoint or launch the original scripts directly in an active run. Preserve the whole run directory when moving between sessions; strict environment matching can prevent cross-session resume. Inspect logs before any manual recovery.

This mode produces new inference artifacts. `replay_v2.py` intentionally accepts only the preserved official input hashes and must not be used to calculate new experimental results by replacing official files. Evaluation of new inference outputs and additional model/dataset support require a separately approved workflow. The five-question test does not establish full-scale robustness, exact GPU determinism, or bitwise reproduction of the historical generation.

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

From the repository root with Python 3.13:

```bash
python -m pip install -r requirements-test.txt
python -m pip install --no-deps -e .
python -m pytest -q -rxX
```

This is the complete CPU test suite, including `src/test_match_192.py` and `tests/test_frozen_integrity.py`. The [CPU checks workflow](../.github/workflows/cpu-checks.yml) uses the same command on pushes, pull requests and manual dispatch. It does not install GPU libraries, download model weights or run research notebooks. The published CPU replay and GPU runner revisions passed [CPU checks run 52615063765](https://github.com/EgorCOStylev/rubq-answer-form-check/actions/runs/52615063765) and [CPU checks run 52622867515](https://github.com/EgorCOStylev/rubq-answer-form-check/actions/runs/52622867515), respectively. These jobs do not replace the separate Kaggle acceptance runs.

### Known matching discrepancies

The 29 December audit recorded 69 passing and two failing pytest cases. Both are date-related: the frozen rule accepts `860 год примерно` against `0860-01-01T00:00:00Z`, and `1991` against `1991-12-26T00:00:00Z`. `match_date_main` accepts a parsed matching year when the answer contains no month or day. The second expectation also conflicts with the wording in `docs/protocol/match_192.md`, which says that a year against a full date is not automatically an error. The original module docstring and test expectations reflect a stricter policy. The approved implementation and published results remain frozen.

Only those two cases are marked `xfail(strict=True, raises=AssertionError)`. Their original assertions are preserved. An unexpected pass fails the suite; other exceptions are not accepted as expected failures. They remain open scientific/protocol discrepancies until explicitly resolved. Do not remove the marks or rewrite matching behavior simply to obtain a green run.

### Frozen artifacts

The [baseline inventory](../tests/frozen_sha256.json) contains SHA-256 values for 78 files from revision `75215daeca2c7001ea16db50f2b0eb5dee63b8df`: all files in the original `data/`, `results/` and `notebooks/` trees, the analysis plan, matching implementation and notes, matching harness, fixed main-analysis parameters and annotation guidelines. Do not regenerate the baseline from modified files. For an approved relocation, carry the original digest forward and review the path change separately. New experiment artifacts may be added without replacing existing ones.

The integrity suite also checks all 18 repository-local file entries in the two official manifests, main-run UID uniqueness and alignment, generation and NLI shapes, label counts, frozen subset sizes and overlap constraints, and the blind validation records. The external RuBQ dataset hash is recorded in the official manifest but is not checked by this repository-only suite. A matching checksum demonstrates byte integrity, not independent metric reproduction.

`requirements-test.txt` pins direct CPU-test dependencies separately from the existing `requirements.txt` and historical environment snapshots. It is not a full dependency lockfile or an exact reproduction of the experiment environment. The preparation run used Python 3.13.5 and the pinned numeric/test library versions, but pymorphy3 and its dictionaries were unavailable locally, so matching tests used their existing fallback. The CI specification includes the historical morphological package versions; the first GitHub Actions run (52598124615) completed successfully on 29 December 2026.

## Package entry points and protected paths

Install the project in editable mode from the repository root after selecting the appropriate requirements file:

```bash
python -m pip install --no-deps -e .
python -m rubq_answer_form_check.pipeline.replay_v2 --help
python -m rubq_answer_form_check.pipeline.run_gpu --help
```

The compatibility commands `python src/replay_v2.py` and `python src/run_gpu.py` use the same implementations. The package requires its checkout and protected artifacts; standalone wheel deployment is not supported. Imports of the CLI modules do not load models. Historical research scripts retain flat imports and are staged in an isolated workspace by the CLI or pytest. They are not a general public package API.

The [relocation map](../tests/artifact_relocations.json) registers all 27 original Python sources and seven scientific Markdown documents. The [resolver](../src/rubq_answer_form_check/pipeline/artifact_paths.py) verifies the unchanged 78-file inventory, source and document digests, and explicit paths. It rejects missing or duplicate locations, invalid targets, symlinks in protected paths, duplicate JSON keys and byte mismatches. Only Python sources are staged. The `.gitattributes` rule preserves the original line endings of the analysis plan. Keep historical paths in frozen documents, notebooks and manifests unchanged. Resume GPU runs with their original checkout and environment; the resolver, map and wrapper hashes are part of provenance.

## Engineering verification

The engineering regression checkpoint is [`c4284a5`](https://github.com/EgorCOStylev/rubq-answer-form-check/tree/c4284a5aeee328a2f8174ad79573865217832914), with [successful CPU CI](https://github.com/EgorCOStylev/rubq-answer-form-check/actions/runs/52770883245). Compared with baseline `75215daeca2c7001ea16db50f2b0eb5dee63b8df`, 74 original files retain their original paths and bytes, 34 are relocated with identical Git blobs (27 sources and seven documents), and eight are modified (documentation, gitignore and tests). No original file is lost; 37 files are added. The `main-results-v1` tag still points to `1cdb0b2d2b3381df22122e86d67bf8c7c4c4919f`.

External acceptance reports (retain separately; not tracked in the repository):

| Archive | SHA-256 |
|---|---|
| `v2_control_e7g0pc0x_cli_report.zip` | `dd63373bd751262716891447cbe8243fa4da588b12a48be06d9f6dfcceb1ebac` |
| `gpu_cli_acceptance_xheqybvo_report.zip` | `01a60d600dace248e679a8955ba1dd98d805e61ec80210c5562759eaab726fdd` |
| `stage65_cpu_1xd6iqiv_report.zip` | `bae4ea6ff0bda3d456a71f99ebcea4687b29138ce9a9034b20b35da1611575ea` |
| `stage65_gpu_ssmdg3cb_report.zip` | `375033b8eadb8d2eb22cc9b02d503d31f246b2a846ddff79e5819da86c17c51f` |

The latest CPU and GPU reports use the stage 6.5 candidate based on `9fece3e089cede110acf19c5f599f10819b03f0f`. The report archives and listed output digests were checked, and the CPU replay outputs match all five published official files byte for byte. The later line-ending correction restored the original protocol blob; it did not change inference or replay algorithms. The GPU smoke covers five questions and a completed no-op rerun. Earlier acceptance covers controlled time-budget resume, not a hard crash during a JSONL write. The full 1920-question GPU CLI run, exact historical GPU determinism and independent no-CUDA acceptance remain unverified. The two strict expected failures remain open. No new scientific conclusions follow from engineering acceptance.

Routine documentation changes need link, diff and integrity checks. Changes to source paths or replay contracts require relevant regression checks; GPU smoke is required when inference orchestration or its path contracts change. Do not start full inference solely for engineering verification.

## Historical notebook compatibility

Three notebooks explicitly pin `8cd529b1334673b4a9e1f7282fe908929ab5002a`: `step_main_results_v2.ipynb`, `step_match_v2_blind_100.ipynb` and `step_match_v2_blind_100_evaluation.ipynb`. Their recorded dataset and environment constraints still apply.

Nine notebooks clone the repository without a pinned revision and rely on the former flat `src/` layout: `step_calculator_check`, `step_core_signals`, `step_main_checks`, `step_main_results`, `step_main_run`, `step_match_192_check`, `step_match_192_recheck`, `step_sampling_params` and `step_stability_k9` (all `.ipynb`). Do not execute these unchanged against current `main`. In a disposable copy, select the experiment's historical revision before executing its cells. [`6a99cdb`](https://github.com/EgorCOStylev/rubq-answer-form-check/tree/6a99cdb37819f2d77ef0a7418fa19bad2598a691) is the last flat-layout checkpoint and a path-compatibility reference, not proof of exact historical reproduction. The two early notebooks `step2_generate.ipynb` and `step34_metrics.ipynb` clone RuBQ rather than this repository. Notebook verification was static only; historical execution and notebook reorganization are deferred.

## Historical execution order

The paths in this section describe the historical flat-layout checkout, not the current package. In particular, the original result writer still targets `src/main_results.md`; never run it against the current authoritative checkout.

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
