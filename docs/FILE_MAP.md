# File map

Current research file locations grouped by stage, followed by historical engineering checkpoints. Paths are relative to the repository root. For the reading order and the results see the [README](../README.md). Status and dependency notes follow the stage inventory.

## Analysis plan

| File | Role |
|---|---|
| `docs/protocol/analysis_plan.md` | Plan for the main-run analysis, fixed 2026-10-05, amendments in section 10 |
| `results/main/deviations.md` | Departures from the plan found while running the checks |

## Stage 0a: answer-form check

| Kind | Files |
|---|---|
| Notebooks | `notebooks/step2_generate.ipynb` (generation, GPU), `notebooks/step34_metrics.ipynb` (metrics, CPU) |
| Code | `src/rubq_answer_form_check/data_preparation/step1_data.py` (dataset statistics), `src/rubq_answer_form_check/matching/match.py` (strict and lemma matching, frozen), `src/rubq_answer_form_check/evaluation/metrics.py` (D1, D2, D2_sc, decision rule) |
| Data | `data/sample_ids.json` (300 questions), `data/generations.jsonl` (greedy and 10 samples at T = 1.0) |
| Results | `results/metrics.json`, `results/manual_check.csv` (manual check of lemma merges) |

## Sampling parameters

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_sampling_params.ipynb` |
| Code | `src/rubq_answer_form_check/shared/sp_common.py`, `src/rubq_answer_form_check/data_preparation/sp_select.py` (question draw), `src/rubq_answer_form_check/generation/sp_generate.py`, `src/rubq_answer_form_check/generation/sp_check_eos.py` (stop-condition check), `src/rubq_answer_form_check/evaluation/sp_metrics.py` |
| Notes | `docs/research/sampling_params.md` |
| Data | `data/sampling_params/question_ids.json`, `data/sampling_params/generations_sp.jsonl` |
| Results | `results/sampling_params_metrics.json`, `results/sampling_params_eos_check.json` |

## Core signals (on the 300 questions of stage 0a)

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_core_signals.ipynb` |
| Code | `src/rubq_answer_form_check/signals/signals.py` (self-consistency, tie-aware AURC and AUROC), `src/rubq_answer_form_check/signals/nli_core.py` (NLI logic, classes, semantic entropy), `src/rubq_answer_form_check/signals/run_sc.py`, `src/rubq_answer_form_check/signals/run_nli.py` (fills NLI matrices), `src/rubq_answer_form_check/evaluation/analyze_nli.py` (NLI and lemma agreement) |
| Notes | `docs/research/core_signals.md` |
| Results | `results/sc.json`, `results/nli_bare.jsonl`, `results/nli_qa.jsonl`, `results/nli_agreement.json`, `results/review_top50_bare.csv`, `results/review_top50_qa.csv` |

## LM-Polygraph calculator check

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_calculator_check.ipynb` |
| Code | `src/rubq_answer_form_check/generation/check_calculator.py` |
| Results | `results/calculator_check.json` |

## Main run: generation

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_main_run.ipynb` |
| Code | `src/rubq_answer_form_check/generation/gen_utils.py`, `src/rubq_answer_form_check/generation/main_generate.py` (1920 questions, greedy and 10 samples at configuration B), `src/rubq_answer_form_check/configs/main_params.py` (parameters of the main run), `src/rubq_answer_form_check/evaluation/main_check.py` (generation check), `src/rubq_answer_form_check/signals/run_nli.py` (NLI `qa` matrices) |
| Data | `data/main/generations_main.jsonl` |
| Results | `results/main_generation_check.json`, `results/main/nli_qa.jsonl` |

## Main run, stage A: checks before AUROC

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_main_checks.ipynb` |
| Code | `src/rubq_answer_form_check/evaluation/main_checks.py`, `src/rubq_answer_form_check/evaluation/analyze_nli.py` |
| Notes | `docs/research/main_checks.md` |
| Tests | `tests/test_main_checks.py` |
| Results | `results/main/checks.json`, `results/main/checks_lemma_free.json`, `results/main/review_top50_qa.csv` |

## Main run, stage B: H3, secondary metrics, cost axis (historical v1)

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_main_results.ipynb` |
| Code | `src/rubq_answer_form_check/signals/main_signals.py` (signals on the main data), `src/rubq_answer_form_check/evaluation/main_results.py` (H3, secondary metrics, cost axis, sensitivity), `src/rubq_answer_form_check/matching/match_robust.py` (corrected number and date matching, sensitivity only) |
| Notes | `docs/research/main_results.md` |
| Tests | `tests/test_main_signals.py` |
| Results | `results/main/h3.json`, `results/main/secondary.json`, `results/main/cost_axis.json`, `results/main/sensitivity.json`, `results/main/auroc_vs_K.png` |

## Main run, stage B: stability of the H3 differences to the choice of samples

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_stability_k9.ipynb` |
| Code | `src/rubq_answer_form_check/evaluation/stability_k9.py` (amendment of 2026-10-09 in `docs/protocol/analysis_plan.md`) |
| Results | `results/main/stability_k9.json` |

## Matching-rule development and historical manual checks

| Kind | Files |
|---|---|
| Notebooks | `notebooks/step_match_192_check.ipynb`, `notebooks/step_match_192_recheck.ipynb` (corrected harness; moved from repository root) |
| Code | `src/rubq_answer_form_check/data_preparation/freeze_subsets.py`, `src/rubq_answer_form_check/matching/manual_check_table.py`, `src/rubq_answer_form_check/matching/manual_check_table_192.py`, `src/rubq_answer_form_check/matching/match_192.py`, `src/test_match_192.py` |
| Notes | `docs/protocol/match_192.md` (development history and fresh validation), `docs/annotation_guidelines.md` (prospective criteria) |
| Data | `data/subsets/manual_check_uids.json`, `data/subsets/manual_check_192_uids.json` |
| Results | `results/manual_check_200.xlsx`, `results/manual_check_192_100.xlsx`, `results/recheck_27_11.xlsx`, `results/match_qkind_fix_27_11.json` |

The earlier manual checks are development evidence; the fresh validation below is the primary estimate of rule disagreement.

## Official main-run recount (v2 strict)

| Kind | Files |
|---|---|
| Notebook | `notebooks/step_main_results_v2.ipynb` |
| Notes | `docs/research/main_results_v2.md` |
| Inputs | `data/main/generations_main.jsonl`, `results/main/nli_qa.jsonl` (unchanged) |
| Results | `results/main_v2/h3.json`, `results/main_v2/secondary.json`, `results/main_v2/cost_axis.json`, `results/main_v2/sensitivity.json` |
| Labels and provenance | `results/main_v2/labels_match192_main.jsonl`, `results/main_v2/manifest.json`, `results/main_v2/pip-freeze.txt` |

## Fresh blind validation (6–7 December 2026)

| Kind | Files |
|---|---|
| Notebooks | `notebooks/step_match_v2_blind_100.ipynb`, `notebooks/step_match_v2_blind_100_evaluation.ipynb` |
| Frozen subset | `data/subsets/blind_100_uids.json` |
| Original input | `results/blind_100/blind_100_original.zip` (unlabelled table, UID list, protocol and manifest) |
| Manual labels | `results/blind_100/manual_first.xlsx`, `results/blind_100/manual_intermediate.xlsx`, `results/blind_100/manual_final.xlsx` |
| Results | `results/blind_100/metrics.json`, `results/blind_100/comparison.xlsx`, `results/blind_100/all_labels.jsonl`, `results/blind_100/disagreements.jsonl`, `results/blind_100/uncertain.jsonl` |
| Provenance | `results/blind_100/protocol.md`, `results/blind_100/manifest.json`, `results/blind_100/pip-freeze.txt` |

## Frozen subsets for pending experiments

`data/subsets/threshold_split.json` (960 calibration / 960 holdout), `data/subsets/config_a_check_uids.json` (500 questions). Procedures in `docs/protocol/analysis_plan.md`; these files do not imply completed experiments.

## Tests

| File | Role |
|---|---|
| `tests/test_core_signals.py`, `tests/test_gen_utils.py`, `tests/test_main_checks.py`, `tests/test_main_signals.py` | Existing CPU unit and synthetic integration tests |
| `src/test_match_192.py` | Matching v2 tests, including two explicitly tracked strict expected failures |
| `tests/test_frozen_integrity.py` | SHA-256, manifest, UID, schema and frozen-subset checks |
| `tests/frozen_sha256.json` | Byte-integrity baseline of 78 protected files at 75215da |
| `requirements-test.txt` | Direct CPU-test dependencies |
| `.github/workflows/cpu-checks.yml` | CPU test workflow on push, pull request and manual dispatch |

Run the complete suite with `python -m pytest -q -rxX`. See [reproducibility](REPRODUCIBILITY.md) for installation, the two known discrepancies and verification limits.

## Repository files

`README.md`, `AGENTS.md`, `docs/FILE_MAP.md`, `docs/REPRODUCIBILITY.md`, `docs/EXPERIMENT_HISTORY.md`, `LICENSE` (code, MIT), `data/LICENSE` (data derived from RuBQ 2.0, CC BY-SA 4.0), `requirements.txt`, `.gitignore`.

## Naming note

`results/nli_qa.jsonl` holds the NLI matrices of the 300 questions of stage 0a, `results/main/nli_qa.jsonl` those of the 1920 questions of the main run. The same holds for `review_top50_qa.csv`.

## Component status

Status describes the role of a component, not permission to move or modify it. `shared` may coexist with another status. In particular, historical code and outputs can be required by the current evaluation. All completed experimental records remain protected.

| Component | Status | Notes |
|---|---|---|
| `docs/protocol/analysis_plan.md`, `src/rubq_answer_form_check/matching/match_192.py`, `docs/protocol/match_192.md` | canonical | Frozen protocol and implementation; matching notes also retain historical evidence |
| `docs/annotation_guidelines.md` | canonical | Prospective guidance, documented after validation |
| `notebooks/step_main_results_v2.ipynb`, `results/main_v2/` | canonical | Official recount, including sensitivity outputs and provenance |
| `notebooks/step_match_v2_blind_100*.ipynb`, `results/blind_100/`, `data/subsets/blind_100_uids.json` | canonical | Frozen sample, original annotations and current validation; original inputs are immutable |
| `data/main/generations_main.jsonl`, `results/main/nli_qa.jsonl` | canonical, shared | Inputs to the current recount; also historical experiment artifacts |
| `src/rubq_answer_form_check/matching/match.py`, `src/rubq_answer_form_check/evaluation/main_results.py`, `src/rubq_answer_form_check/signals/main_signals.py`, `src/rubq_answer_form_check/configs/main_params.py` | historical, shared | Used by current analysis workflows; v1 comparison is sensitivity evidence |
| `src/rubq_answer_form_check/shared/sp_common.py`, `src/rubq_answer_form_check/generation/sp_generate.py`, `src/rubq_answer_form_check/generation/gen_utils.py`, `src/rubq_answer_form_check/signals/signals.py`, `src/rubq_answer_form_check/signals/nli_core.py`, `src/rubq_answer_form_check/evaluation/metrics.py` | shared | Reused by multiple stages; verify dataset-specific behavior before extraction |
| `src/rubq_answer_form_check/matching/match_robust.py`, `results/main/sensitivity.json`, `results/main_v2/sensitivity.json` | sensitivity | Alternative specifications and comparisons |
| Other v1 results under `results/main/`, `notebooks/step_main_results.ipynb`, `notebooks/step_stability_k9.ipynb` | historical | Preserve v1 outputs and stability checks |
| Stage 0a, sampling parameters, core signals, calculator check and original generation/check notebooks and artifacts | historical | Completed stages; some files remain dependencies of later stages |
| `notebooks/step_match_192_check.ipynb`, `notebooks/step_match_192_recheck.ipynb`, earlier manual tables and corrected-harness outputs | development, historical | Completed rule-development evidence; not the primary estimate |
| `src/rubq_answer_form_check/data_preparation/freeze_subsets.py`, `src/rubq_answer_form_check/matching/manual_check_table.py`, `src/rubq_answer_form_check/matching/manual_check_table_192.py` | development, historical | Fixed output paths; do not rerun over frozen files |
| `data/subsets/manual_check_uids.json`, `data/subsets/manual_check_192_uids.json` | historical, shared | Exclusion lists for fresh validation |
| `data/subsets/threshold_split.json`, `data/subsets/config_a_check_uids.json` | canonical | Frozen inputs for pending experiments, not completed results |
| `tests/`, `src/test_match_192.py`, `requirements-test.txt`, `.github/workflows/cpu-checks.yml` | shared | CPU verification and byte-integrity protection; two v2 test discrepancies remain open |
| README, AGENTS, navigation docs, licenses and requirements | shared | Repository documentation and infrastructure |

Within `results/main_v2/` and `results/blind_100/`, comparison rows for v1 and v2 soft have a sensitivity or comparative role; this does not change the status of the archived files containing them.

## Static Python dependencies

The table below lists direct local imports (including imports inside functions) from the audited source snapshot 75215da. It is not a complete runtime dependency graph. Notebook cells, file references, external packages and dynamic imports can introduce additional dependencies.

| Module | Direct local imports |
|---|---|
| `src/analyze_nli.py` | `match`, `metrics`, `nli_core`, `sp_common` |
| `src/check_calculator.py` | `sp_check_eos`, `sp_common`, `sp_generate` |
| `src/freeze_subsets.py` | None |
| `src/gen_utils.py` | None |
| `src/main_check.py` | `match`, `metrics`, `sp_common` |
| `src/main_checks.py` | `analyze_nli`, `nli_core`, `sp_common` |
| `src/main_generate.py` | `gen_utils`, `sp_common`, `sp_generate` |
| `src/main_params.py` | None |
| `src/main_results.py` | `main_params`, `main_signals`, `match`, `match_robust`, `sp_common` |
| `src/main_signals.py` | `main_params`, `match`, `metrics`, `nli_core`, `signals`, `sp_common` |
| `src/manual_check_table.py` | `match`, `sp_common` |
| `src/manual_check_table_192.py` | `match`, `match_192`, `sp_common` |
| `src/match.py` | None |
| `src/match_192.py` | None |
| `src/match_robust.py` | `match` |
| `src/metrics.py` | `match` |
| `src/nli_core.py` | `match`, `sp_common` |
| `src/run_nli.py` | `nli_core`, `sp_common` |
| `src/run_sc.py` | `match`, `metrics`, `signals`, `sp_common` |
| `src/signals.py` | `metrics` |
| `src/sp_check_eos.py` | `sp_common`, `sp_generate` |
| `src/sp_common.py` | `match` |
| `src/sp_generate.py` | `sp_common` |
| `src/sp_metrics.py` | `match`, `sp_common` |
| `src/sp_select.py` | `match`, `sp_common` |
| `src/stability_k9.py` | `main_params`, `main_results`, `main_signals`, `match`, `signals`, `sp_common` |
| `src/step1_data.py` | None |
| `src/test_match_192.py` | None |
| `tests/test_core_signals.py` | `analyze_nli`, `match`, `nli_core`, `run_nli`, `run_sc`, `signals` |
| `tests/test_gen_utils.py` | `gen_utils` |
| `tests/test_main_checks.py` | `analyze_nli`, `main_checks`, `match` |
| `tests/test_main_signals.py` | `main_params`, `main_results`, `main_signals`, `match`, `match_robust`, `signals` |

## Path and migration notes

The dependency table uses historical source names. Current paths are recorded in the stage inventory above and in `tests/artifact_relocations.json`.

- The current recount notebook reads saved generations and `results/main/nli_qa.jsonl` and reuses the matching and main-analysis modules at a pinned historical revision. Moving files in the current branch does not alter that revision, but new workflows must retain compatible entry points and artifact references.
- The fresh blind evaluation uses the earlier subset UID lists to check exclusions and verifies archived inputs by hash.
- `sp_common.py` is imported across stages and contains both common utilities and experiment-specific parameters. It is not a candidate for blind relocation.
- Generation and annotation scripts can write to tracked paths; `sp_select.py` also has top-level file operations. Do not import or execute historical scripts casually.
- `src/analysis_plan.md` historically mentions `manual_check_200.csv`; the preserved table is `results/manual_check_200.xlsx`. The historical text remains unchanged.
- The figure referenced by `src/main_results.md` is available at [results/main/auroc_vs_K.png](../results/main/auroc_vs_K.png). The historical relative link is not changed here.
- `results/sc_strict.json` is a possible output of a historical mode, not a required stored artifact.

Before any migration, check consumers, record the intended path changes and validate behavior against the original revision.

## Standalone CPU replay

| File | Role |
|---|---|
| `src/rubq_answer_form_check/pipeline/replay_v2.py` | Replay orchestration using frozen v2 computations; external output only |
| `requirements-replay.txt` | Package versions observed in the successful control run |
| `tests/test_replay_v2.py` | Output isolation and exact comparison checks |

The entry point depends on the existing `main_signals`, `main_params`, `match`, `match_192`, `metrics` and `sp_common` modules. Stage 6.2 stages hash-verified copies of the original research modules for flat imports; no original paths are moved.

## Isolated GPU workflow

| File | Role |
|---|---|
| `src/rubq_answer_form_check/pipeline/run_gpu.py` | External run orchestration, source/model pins, resume checks and provenance; no inference algorithms changed |
| `requirements-gpu.txt` | Direct dependency versions observed in the Kaggle T4 smoke run; platform PyTorch is separate |
| `tests/test_run_gpu.py` | CPU-only guard, checkpoint and mocked orchestration checks |

The entry point copies the existing `main_generate.py`, `run_nli.py`, `sp_generate.py`, `sp_common.py`, `gen_utils.py`, `match.py` and `nli_core.py` plus `data/generations.jsonl` into the external run. Its reference hashes and relative paths must be reviewed during an approved migration. It does not write new data to the repository or alter official outputs. Permanent CLI acceptance passed on Kaggle T4 on 29 December 2026 (UTC), including time-budget exits, resume and no-op reuse. Full-scale inference remains untested. See [reproducibility](REPRODUCIBILITY.md) for the pre-migration checkpoint.

## Controlled source relocation (stage 6.2)

| File | Role |
|---|---|
| `src/rubq_answer_form_check/pipeline/artifact_paths.py` | Validates explicit source relocations against the original 27 source digests and the unchanged frozen inventory; stages flat source imports for CPU replay |
| `tests/artifact_relocations.json` | Versioned approved old-to-new path mapping, initially empty |
| `tests/test_artifact_paths.py` | CPU tests for valid and invalid mappings, preserved digests, staged imports and GPU source copying |

CPU Integrity, CPU Replay and GPU Full use the same path resolver. No research file has been moved in this change. Data, results, historical notebook and documentation paths remain fixed. See [reproducibility](REPRODUCIBILITY.md) for scope and acceptance requirements.

## Package entry points (stage 6.3)

| File | Role |
|---|---|
| `pyproject.toml` | Editable installation metadata, no automatic experiment dependencies |
| `src/rubq_answer_form_check/__init__.py`, `src/rubq_answer_form_check/pipeline/__init__.py` | Package markers |
| `src/replay_v2.py`, `src/run_gpu.py` | Compatibility CLI wrappers |
| `tests/test_package_entrypoints.py` | CLI parity, package imports and lightweight import checks |

Only infrastructure is moved. The 27 original research modules and all protected paths retain their existing layout at this stage.

## Matching relocation (stage 6.4.1)

The original paths `src/match.py`, `src/match_192.py` and `src/match_robust.py` now resolve via `tests/artifact_relocations.json` to `src/rubq_answer_form_check/matching/` with unchanged source bytes. Historical references above retain their original meaning. The root `conftest.py` stages verified research sources for legacy unit tests. `tests/test_matching_package.py` checks direct package imports and legacy staging. The sensitivity module `match_robust.py` still uses a flat import and is executed via legacy staging; it is not a standalone public package API.

## Generation relocation (stage 6.4.2)

`gen_utils.py`, `main_generate.py` and `sp_generate.py` are stored in `src/rubq_answer_form_check/generation/` with unchanged bytes. Their original paths resolve through the relocation map. `gen_utils` supports direct package imports; the inference scripts retain flat imports and execute through the staged GPU workspace. `tests/test_generation_package.py` verifies the helper and actual GPU source copying without model loading.

## Confidence signals and NLI relocation (stage 6.4.3)

`signals.py`, `main_signals.py`, `nli_core.py`, `run_nli.py` and `run_sc.py` are stored in `src/rubq_answer_form_check/signals/` with unchanged bytes. Their original paths resolve through the relocation map. The legacy flat imports are preserved through verified staging for CPU replay, tests and GPU inference. `analyze_nli.py` remains in `src/` for the evaluation block because it summarizes and compares stored NLI results. No standalone public signal API is introduced. `tests/test_signals_package.py` checks staged imports and the GPU NLI source copies.

## Evaluation relocation (stage 6.4.4)

`metrics.py`, `main_results.py`, `analyze_nli.py`, `sp_metrics.py` and `stability_k9.py` are stored in `src/rubq_answer_form_check/evaluation/` with unchanged bytes. The relocation map and verified flat staging preserve their historical imports. `tests/test_evaluation_package.py` checks staged module origins and small deterministic calculations. Historical output paths and statistical protocols remain unchanged.

## Parameters and data preparation relocation (stage 6.4.5)

`main_params.py` is stored in `src/rubq_answer_form_check/configs/` and `sp_common.py` in `src/rubq_answer_form_check/shared/`; the latter retains its mixed sampling, loading and matching dependencies. `step1_data.py` and `freeze_subsets.py` are stored in `src/rubq_answer_form_check/data_preparation/`. All four retain their original bytes. The verified flat staging mechanism preserves the historical import names. `tests/test_parameters_data_package.py` checks these relocations and read-only parameter and data helper contracts. No frozen subsets are regenerated.

## Auxiliary research scripts relocation (stage 6.4.6)

The remaining seven research scripts are relocated without source edits: `check_calculator.py` and `sp_check_eos.py` to `generation/`; `main_check.py` and `main_checks.py` to `evaluation/`; `manual_check_table.py` and `manual_check_table_192.py` to `matching/`; `sp_select.py` to `data_preparation/`. All 27 frozen research sources now have registered relocations. The two CLI wrappers and historical matching test remain in `src/`. These historical scripts are not public package APIs. `tests/test_auxiliary_package.py` checks all relocations and a read-only staged smoke test.

## Scientific document relocation (stage 6.5)

The seven scientific Markdown files now reside in `docs/protocol/` and `docs/research/`, with all original bytes preserved. The relocation map includes 27 source files and seven documents. Only Python sources are staged for legacy execution. Historical file references inside frozen documents, code and notebooks are intentionally unchanged. The historical figure reference in `docs/research/main_results.md` is resolved for readers by the [original figure](../results/main/auroc_vs_K.png). See the [protocol](protocol/analysis_plan.md), [matching specification](protocol/match_192.md), and [official recount](research/main_results_v2.md).
