# Reproducibility

This guide documents existing workflows. CPU integrity checks and a GitHub Actions workflow are defined below. The standalone CPU replay has passed its separate Kaggle acceptance run. The isolated GPU CLI has passed its separate Kaggle T4 acceptance run. Run experiments in separate working copies and never replace frozen inputs or published outputs with reproduced files.

## Existing execution modes

| Mode | Current availability |
|---|---|
| CPU integrity checks | Automated CPU tests, frozen-file hashes, manifest checks and UID/schema validation |
| CPU metrics replay | Verified standalone v2 CLI; official v2 and blind-validation notebooks in Kaggle |
| GPU experiment | Verified five-question generation/QA-NLI CLI; historical notebooks retained |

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

## Engineering checkpoint before file migration

The pre-migration checkpoint is commit `3acfd1ad5b0cff58eda7d8ed3d1b67c10528fdab`, plus this documentation-only update. Compared with baseline `75215daeca2c7001ea16db50f2b0eb5dee63b8df`, the checkpoint has 129 tracked files (116 originally), no removed files and 78 unchanged protected blobs. Only three original files differ: README, the file map and the two strict expected-failure marks in the matching tests. The historical tag `main-results-v1` points to `1cdb0b2d2b3381df22122e86d67bf8c7c4c4919f` at the checkpoint.

Acceptance evidence (external report archives, not tracked in the repository):

| Report | SHA-256 |
|---|---|
| `v2_control_e7g0pc0x_cli_report.zip` | `dd63373bd751262716891447cbe8243fa4da588b12a48be06d9f6dfcceb1ebac` |
| `gpu_cli_acceptance_xheqybvo_report.zip` | `01a60d600dace248e679a8955ba1dd98d805e61ec80210c5562759eaab726fdd` |

The CPU report outputs were compared byte for byte with the original five published files; the GPU report output hashes and the tested candidate hashes were independently checked. The published GPU candidate files and CPU runner/requirements match the accepted local candidate Git blobs. Preserve the external reports separately for audit. The GPU test verifies bounded execution and normal resume after a time-budget exit, not a hard crash during a JSONL write. The full 1920-question GPU run and independent no-CUDA acceptance session were not performed. Historical model revisions remain unknown, and evaluation of new inference outputs is outside this checkpoint. The two matching discrepancies remain open.

During file migration, preserve historical manifests and their original path semantics, carry forward frozen content digests rather than recalculating a baseline from edited files, and review hard-coded path and hash dependencies in both CLI entry points. Run CPU integrity checks after each logical move; require exact CPU replay before accepting changes affecting its paths or dependencies. Re-run GPU smoke acceptance when inference orchestration or its path contracts change. Do not start a full GPU run solely for migration.

## Controlled source relocation (stage 6.2)

The [historical checksum inventory](../tests/frozen_sha256.json) is unchanged and its own digest is verified before resolving any move. [artifact_paths.py](../src/rubq_answer_form_check/pipeline/artifact_paths.py) also retains the 27 source digests from the accepted CPU replay at `0157d1d394bd4e82d27add01b127dbae4b30b0d4`. The [relocation map](../tests/artifact_relocations.json) starts empty. It is an explicit versioned mapping of historical source paths to approved new repository-relative paths. Only those 27 Python files may be registered at this stage, and their filenames must remain unchanged within `src/rubq_answer_form_check/`. Data, results, notebooks and historical documentation retain their original paths.

For example, after an approved move of `src/match.py`:

```json
{"version": 1, "relocations": {"src/match.py": "src/rubq_answer_form_check/matching/match.py"}}
```

This is an example, not an actual registered relocation. Never update historical digests to accommodate changed content. Missing files, conflicting old and new locations, unregistered moves, invalid targets, symlinks, duplicate JSON keys and byte mismatches are rejected. The complete map is validated before use; no basename search or fallback to a different file is performed.

CPU Integrity verifies the original 78 protected artifacts and all 27 research source digests. CPU Replay verifies and copies the original source bytes into an external temporary directory for the legacy flat imports; the numerical functions and official data paths are unchanged. GPU Full resolves the same registered source locations before copying its seven required modules into the existing external run layout. Both CLI manifests record the relocation-map and resolver digests. The changed runner and checkpoint configuration deliberately do not resume runs created with the earlier runner revision; finish those runs using the original checkout and environment.

The resolver is not a general package import mechanism. Existing direct research-script invocations and historical notebook paths are unchanged while the map is empty. Migration of real files requires separate import, notebook and CLI compatibility checks. The new path mechanism has CPU unit and mocked orchestration coverage; separate exact CPU replay and manual GPU acceptance are required before treating the candidate as accepted. No full-scale GPU run is required for this step.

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

## Package entry points (stage 6.3)

Install the project in editable mode from the repository root, after selecting the appropriate requirements file:

```bash
python -m pip install --no-deps -e .
python -m rubq_answer_form_check.pipeline.replay_v2 --help
python -m rubq_answer_form_check.pipeline.run_gpu --help
```

The original commands `python src/replay_v2.py` and `python src/run_gpu.py` remain supported. Both interfaces use the same implementations. The package still requires its checkout and protected artifacts; a standalone wheel deployment is not supported. No model or dataset is downloaded on import. The CPU CI installs the package and checks both module entry points outside the checkout. At stage 6.3 research modules remained unchanged in their original locations. The source path resolver is now in the pipeline package; provenance records its actual implementation hash. Resume an existing GPU run on its original revision and environment, because its wrapper hash and checkout provenance are part of the compatibility check. Stage 6.3 GPU and exact replay acceptance passed in Kaggle; CI passed at `6a99cdb`.

## Matching relocation (stage 6.4.1)

Three matching modules are stored under `src/rubq_answer_form_check/matching/` and retain their original SHA-256 values. The supported pipeline commands still stage the verified flat sources. The root pytest configuration stages those same sources for legacy unit tests; pytest importlib mode prevents collection from shadowing the staged modules with the remaining flat files; use `python -m pytest -q -rxX` rather than direct unittest discovery. New code can import `rubq_answer_form_check.matching.match` and `rubq_answer_form_check.matching.match_192` after editable installation. The frozen sensitivity module `match_robust.py` still imports `match` by its original flat name; use the historical staged execution path, not a standalone package import. No global import aliases are installed by the package.

Historical notebooks and direct legacy script invocations that require the old flat paths must use the appropriate pre-migration checkout (the last flat-layout checkpoint is `6a99cdb37819f2d77ef0a7418fa19bad2598a691`; earlier pinned revisions take precedence). This does not claim that every historical notebook has been rerun. CPU/GPU acceptance of the matching relocation is pending.

## Generation relocation (stage 6.4.2)

The three generation modules are relocated without source edits. The GPU runner stages the same verified flat source layout, preserving prompts, model pins, sampling and EOS handling. Only `gen_utils` is exposed for direct package use; the original inference scripts still require the staged environment. `sp_common.py` remains at its original path. Matching relocation acceptance passed in Kaggle and CI passed at `0b7103e`. Generation relocation CPU/GPU acceptance remains pending. Historical notebook execution policy is unchanged.

## Confidence signals and NLI relocation (stage 6.4.3)

Five confidence signal and NLI modules are relocated without source edits. CPU replay and legacy tests use the verified flat source stage; GPU inference copies the original NLI sources through the same resolver. The historical imports remain unchanged, so direct imports of the frozen signal modules from the package are not supported as a public API. Generation relocation CPU/GPU acceptance passed in Kaggle and CI passed at `4b5b4c9`. Confidence signals and NLI relocation acceptance remains pending. Historical notebook execution policy is unchanged.

## Evaluation relocation (stage 6.4.4)

Five evaluation modules are relocated without source edits. CPU replay and tests retain the verified flat import environment. These modules are not standalone public package APIs; do not execute historical result writers against the official output directories during verification. Confidence signals and NLI relocation CI passed at `ae81153`. Evaluation relocation CPU/GPU acceptance remains pending. Historical notebook execution policy is unchanged.

## Parameters and data preparation relocation (stage 6.4.5)

Four modules are relocated without source edits. `main_params.py` retains the fixed main-analysis configuration; `sp_common.py` retains the original shared sampling and data-loading helpers and requires the staged flat imports. No generic configuration engine or dataset abstraction is introduced. `step1_data.py` and `freeze_subsets.py` remain historical scripts, not new pipeline entry points. Do not run the subset writer against tracked data or regenerate the frozen subsets during verification. Tests use read-only checks and synthetic input files outside the checkout. Evaluation relocation CPU/GPU acceptance passed in Kaggle and CI passed at `86dd849`. Parameters and data preparation relocation CPU/GPU acceptance remains pending. Historical notebook execution policy is unchanged.

## Auxiliary research scripts relocation (stage 6.4.6)

The seven auxiliary scripts retain their original bytes and historical flat imports. All 27 research source relocations are registered. Never import `sp_select.py` during verification: it writes a frozen subset at import time. Never run historical annotation writers against official tables. The calculator and EOS checks require GPU dependencies; the calculator can install packages at runtime. Use disposable historical checkouts for these workflows. The new regression test checks source syntax without executing the hazardous scripts and exercises `main_checks.semantic_entropy_check` on synthetic data in a temporary directory. Parameters and data preparation relocation CI passed at `098004a`. Auxiliary relocation CI passed at `9fece3e`; see stage 6.5 below.

## Scientific document relocation (stage 6.5)

The resolver now permits the seven exact document destinations listed in `DOCUMENT_TARGETS`, in addition to the original 27 source relocations. The document digests come from pre-relocation revision `9fece3e089cede110acf19c5f599f10819b03f0f`; the two already protected document digests match the unchanged 78-file inventory. Unregistered documents must retain their original path and digest. `stage_sources()` still copies exactly 27 Python sources and no documents. Data, results, notebooks and historical source bytes remain unchanged. Current protocol and research report paths are listed in the [file map](FILE_MAP.md). Older sections describe their respective checkpoints. Historical notebook references and output paths are retained; use the appropriate historical checkout in an isolated workspace. CPU/GPU acceptance of stage 6.5 remains pending. The stage 6.4.6 CI passed at `9fece3e`.
