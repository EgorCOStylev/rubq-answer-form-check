# Reproducibility

This guide documents existing workflows. CPU integrity checks and a GitHub Actions workflow are defined below. A candidate standalone CPU replay entry point is provided below; the extracted CLI requires a separate acceptance run. Run experiments in separate working copies and never replace frozen inputs or published outputs with reproduced files.

## Existing execution modes

| Mode | Current availability |
|---|---|
| CPU integrity checks | Automated CPU tests, frozen-file hashes, manifest checks and UID/schema validation |
| CPU metrics replay | Official v2 and blind-validation notebooks in Kaggle |
| GPU experiment | Existing generation and NLI notebooks in Kaggle |

## Official v2 metrics replay

Open [step_main_results_v2.ipynb](../notebooks/step_main_results_v2.ipynb) in a clean Kaggle CPU session with Internet enabled. It clones the repository, installs required packages, reads the saved generations and NLI matrices and writes outputs under `/kaggle/working/main_v2_official/`, with a ZIP archive alongside that directory.

The [official manifest](../results/main_v2/manifest.json) records:

- Repository revision: `8cd529b1334673b4a9e1f7282fe908929ab5002a`.
- RuBQ revision: `fade3eae6a4807c35b19cfce20dfa805fc8c0cdf`.
- Python 3.13.18; numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, pymorphy3 2.0.6 and pymorphy3-dicts-ru 2.4.417150.4580142.

The notebook pins the repository revision, but its original `RUBQ_SHA = None` setting resolves the dataset revision at runtime. For an exact replay, set that parameter in a disposable notebook copy to the recorded RuBQ SHA before running. Verify the input hashes against the official manifest. Its package installation is not fully pinned either: record and compare the actual environment with [pip-freeze.txt](../results/main_v2/pip-freeze.txt). The historical notebook remains unchanged.

## Standalone CPU replay (v2)

The temporary control notebook on 29 December 2026 reproduced all five official output files byte for byte in Kaggle CPU. The standalone entry point extracts the same orchestration and calls the existing frozen modules. The CLI itself requires an acceptance run before it can be considered verified.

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

The output directory must be new and outside the repository. The command checks the source, dataset and official artifact hashes, package versions and UID alignment before or during computation. It returns nonzero on any byte mismatch of the five official outputs. No numerical tolerance is used for acceptance. The diagnostic signals have no historical per-UID reference. The manifest records the actual checkout and environment; the dataset is verified by its official content hash. No model weights are required. The CPU control run took about eight minutes for computation; the CLI runtime has not been measured. GPU workflows remain unchanged.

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

This is the complete CPU test suite, including `src/test_match_192.py` and `tests/test_frozen_integrity.py`. The [CPU checks workflow](../.github/workflows/cpu-checks.yml) uses the same command on pushes, pull requests and manual dispatch. It does not install GPU libraries, download model weights or run research notebooks. Check the actual GitHub Actions run before treating the workflow as verified.

### Known matching discrepancies

The 29 December audit recorded 69 passing and two failing pytest cases. Both are date-related: the frozen rule accepts `860 год примерно` against `0860-01-01T00:00:00Z`, and `1991` against `1991-12-26T00:00:00Z`. `match_date_main` accepts a parsed matching year when the answer contains no month or day. The second expectation also conflicts with the wording in `src/match_192.md`, which says that a year against a full date is not automatically an error. The original module docstring and test expectations reflect a stricter policy. The approved implementation and published results remain frozen.

Only those two cases are marked `xfail(strict=True, raises=AssertionError)`. Their original assertions are preserved. An unexpected pass fails the suite; other exceptions are not accepted as expected failures. They remain open scientific/protocol discrepancies until explicitly resolved. Do not remove the marks or rewrite matching behavior simply to obtain a green run.

### Frozen artifacts

The [baseline inventory](../tests/frozen_sha256.json) contains SHA-256 values for 78 files from revision `75215daeca2c7001ea16db50f2b0eb5dee63b8df`: all files in the original `data/`, `results/` and `notebooks/` trees, the analysis plan, matching implementation and notes, matching harness, fixed main-analysis parameters and annotation guidelines. Do not regenerate the baseline from modified files. For an approved relocation, carry the original digest forward and review the path change separately. New experiment artifacts may be added without replacing existing ones.

The integrity suite also checks all 18 repository-local file entries in the two official manifests, main-run UID uniqueness and alignment, generation and NLI shapes, label counts, frozen subset sizes and overlap constraints, and the blind validation records. The external RuBQ dataset hash is recorded in the official manifest but is not checked by this repository-only suite. A matching checksum demonstrates byte integrity, not independent metric reproduction.

`requirements-test.txt` pins direct CPU-test dependencies separately from the existing `requirements.txt` and historical environment snapshots. It is not a full dependency lockfile or an exact reproduction of the experiment environment. The preparation run used Python 3.13.5 and the pinned numeric/test library versions, but pymorphy3 and its dictionaries were unavailable locally, so matching tests used their existing fallback. The CI specification includes the historical morphological package versions; the first GitHub Actions run (52598124615) completed successfully on 29 December 2026.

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
