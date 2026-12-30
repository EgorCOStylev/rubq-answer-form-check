# Repository instructions

## 1. Scope

This repository contains research code, experimental data, evaluation results and reproducibility materials for LLM confidence estimation on Russian question-answering datasets.

Maintain scientific integrity, computational reproducibility and engineering consistency across all contributions, regardless of the development tool or AI agent used.

Follow the approved project plan. Do not expand the current task without explicit approval.

## 2. Sources of truth

- `docs/protocol/analysis_plan.md`: analysis protocol and dated amendments.
- `docs/protocol/match_192.md`: answer matching v2 specification and validation history.
- `src/rubq_answer_form_check/matching/match_192.py`: frozen v2 matching implementation.
- `docs/annotation_guidelines.md`: semantic annotation guidelines.
- `docs/FILE_MAP.md`: repository navigation.
- `results/main_v2/`: official v2 evaluation results.
- `results/blind_100/`: held-out sample validation materials.
- `main-results-v1`: historical experiment snapshot.

Historical documents may contain superseded results. Consult dated amendments and experiment manifests.

If sources conflict, report the discrepancy. Do not silently select or rewrite a scientific interpretation.

## 3. Research integrity

- Do not modify frozen matching rules, evaluation protocols, labels, seeds or statistical decision criteria without explicit approval.
- Preserve the `main-results-v1` tag and historical results.
- Do not overwrite official results during testing or reproduction.
- Do not regenerate frozen subsets or manual annotation tables without explicit approval.
- Preserve experiment manifests and dependency snapshots.
- Report discrepancies between tests, implementation and documented protocols.
- Keep engineering changes separate from methodological changes.

## 4. Development principles

- **Methodology First:** follow the approved research protocol.
- **Reuse Before Build:** inspect existing implementations before creating new components.
- **Compute Awareness:** estimate execution time and resource requirements.
- **Reproducibility by Design:** record configurations, versions, seeds and provenance.
- **Artifact Management:** preserve intermediate and final computational outputs.
- **Separation of Concerns:** separate research narratives from reusable infrastructure.
- **Keep It Simple:** introduce abstractions only when justified by actual requirements.
- **Progressive Testing:** validate small workloads before expensive experiments.
- **Definition of Done:** establish and verify acceptance criteria.
- **Feature Freeze:** keep unrelated improvements outside the current task.

## 5. Repository organization

Current directories:

- `src/`: computational package, compatibility CLI wrappers and historical matching tests.
- `notebooks/`: experimental workflows and execution entry points.
- `data/`: generation records, dataset materials and frozen subsets.
- `results/`: evaluation outputs, validation materials and experimental provenance.
- `docs/`: repository navigation, scientific protocols and research reports.
- `tests/`: automated tests.

The package is under `src/rubq_answer_form_check/`. Use `pipeline/replay_v2.py` and `pipeline/run_gpu.py` through the package entry points or compatibility wrappers in `src/`. The frozen research modules retain historical flat imports; verified staging is intentional, not a general public API.

Preserve the original bytes of frozen files, including line endings. Use `tests/artifact_relocations.json` for approved moves and retain `tests/frozen_sha256.json` unchanged. Do not bypass the resolver or normalize the protected protocol file. Follow the current repository structure until an approved migration changes it.

Classify components by their documented roles:

- `canonical`: current authoritative implementation or artifact.
- `sensitivity`: alternative specification or sensitivity analysis.
- `historical`: completed historical experiment or superseded result.
- `development`: exploratory or unfinished work.
- `shared`: reusable component serving multiple workflows.

Historical components may remain active dependencies. Verify their consumers before relocation or removal.

## 6. Code conventions

- Follow existing naming and formatting conventions in the affected modules.
- Use descriptive English identifiers and consistent terminology.
- Prefer focused functions with explicit inputs and outputs.
- Keep computational logic separate from file operations where practical.
- Avoid unnecessary classes, wrappers and abstraction layers.
- Avoid duplicating existing implementations.
- Keep comments and docstrings concise. Explain non-obvious decisions and constraints.
- Do not introduce unrelated formatting changes.
- Avoid import-time file writes, network requests and expensive computations in new modules.
- Validate required inputs explicitly.
- Do not introduce new dependencies without a demonstrated need.

Do not apply these conventions retroactively to frozen implementations unless explicitly approved.

## 7. Notebook conventions

Notebooks serve as research narratives and experiment entry points.

For new notebooks:

- Introduce the experiment objective and input data.
- Explain the purpose of each substantive computational stage.
- Keep environment setup compact.
- Reuse repository modules where appropriate.
- Preserve the sequential relationship between calculations, results and conclusions.
- Include exact execution instructions and relevant configurations.
- Distinguish measured results from interpretations and limitations.
- Avoid decorative banners, redundant output and excessive infrastructure code.

Preserve completed experimental notebooks and their original outputs. Nine historical notebooks clone an unpinned repository and depend on the old layout; use a disposable historical copy and select an appropriate revision. Do not silently update those notebooks or treat a compatible layout as proof of exact historical reproducibility.

## 8. Experiment execution

Maintain a distinction between:

1. CPU integrity checks.
2. CPU metrics replay using preserved artifacts.
3. Full experiments requiring model inference or GPU resources.

For new workflows:

- Support reuse of existing valid artifacts where practical.
- Avoid unnecessary regeneration or model loading.
- Separate experimental configuration from reusable computations where justified.
- Record model and dataset revisions.
- Record seeds, generation parameters and software versions.
- Write reproduced outputs separately from official results.
- Preserve UID alignment between related artifacts.

Do not automatically launch GPU-intensive experiments or download large models during routine verification.

Historical environment snapshots must remain separate from actively maintained dependency specifications.

## 9. Extensibility

New models, datasets and evaluation configurations should reuse existing infrastructure wherever their requirements permit.

- Inspect available generation, matching, signal and metric implementations before adding new ones.
- Avoid copying the entire pipeline for each experiment.
- Isolate model-specific and dataset-specific behavior where practical.
- Preserve compatibility with existing artifact formats unless an approved migration requires changes.
- Do not assume that a dataset-specific matching rule is universally applicable.
- Introduce configuration files and extension interfaces only when they address concrete requirements.
- Document new components in the repository map.

Do not create speculative infrastructure for experiments that have not been approved.

## 10. Documentation and visual style

- Follow the established documentation language and terminology.
- Use direct, technically precise prose.
- Avoid unnecessary formalities, generic filler and em dashes.
- Keep README focused on research context, results, navigation and reproduction.
- Keep detailed experimental history accessible through supporting documentation.
- Preserve exact reported values, uncertainty intervals and methodological limitations.
- Keep tables and figures consistent with existing analytical conventions.
- Preserve source data and mathematical accuracy when redesigning figures.
- Avoid unnecessary decorative elements.
- Bookplot may be used for README figures following approval. Do not introduce it into computational dependencies without approval.

## 11. Change management

- Work within the currently approved task and project stage.
- Inspect affected files and dependencies before making changes.
- Prefer small, reversible modifications.
- Separate documentation changes, file relocations, behavioral refactoring and methodological changes.
- Do not remove historical files without verifying their purpose and dependencies.
- Preserve published history and existing tags.
- Update affected imports, paths and documentation after approved relocations.
- Record unrelated improvement ideas as deferred tasks.
- Do not perform unsolicited commits, pushes or repository-wide refactoring.

## 12. Verification

Before completing a change:

- Review the diff for unintended modifications.
- Verify affected imports, paths and notebook references.
- Run relevant existing tests.
- Check affected frozen artifacts against their recorded checksums.
- Verify required data schemas and UID alignment.
- Require byte-for-byte equality for official v2 replay. For new experiments, define acceptance criteria and any numerical tolerance before comparison. Match verification effort to the affected workflow: documentation-only changes need path and integrity checks, not repeated model inference.
- Report failed tests and unresolved discrepancies.
- State which checks could not be performed.

A passing test suite does not establish scientific validity by itself.

Do not mark work as complete if its acceptance criteria have not been met.

## 13. Communication

Report:

- Changes made.
- Reasons for those changes.
- Verification performed.
- Unresolved issues and limitations.
- Decisions requiring approval.

Use concise documentation and descriptive, single-line commit messages.

Maintain consistency with the repository and its approved development plan.
