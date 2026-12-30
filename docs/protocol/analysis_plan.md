# Analysis plan for the main run

Status: fixed on 2026-10-06, before any AUROC or AURC was computed on the main-run data. Later changes are recorded in a dated "Amendments" section at the end of this file and are not made in place.

## 1. Scope

Data: `data/main/generations_main.jsonl` and `results/main/nli_qa.jsonl` (1920 answerable RuBQ 2.0 test questions; one greedy answer and 10 samples per question at T = 0.7, top_k = 0, top_p = 0.95; Qwen2.5-7B-Instruct, NF4).

Quantities computed on these data before this file was committed: generation checks only (counts of questions, duplicates, errors, answers without eos, one-token samples, degenerate samples; reproducibility against earlier stages). No signal was evaluated against correctness.

## 2. Information available before the plan was fixed

The following results exist from earlier stages and could have influenced the choices below.

- Stage 0a (300 of the 1920 questions, samples at T = 1.0, top_k = 0, top_p = 1.0): the share of correctness verdicts that change between strict and lemma matching (D1 = 2.2%), self-consistency AUROC against greedy error under lemma grouping (0.823), and agreement of two NLI inputs with lemma grouping (`bare` 11.3% vs `qa` 8.5% of sample pairs).
- A rough power estimate on the same 300 questions (approximate word-stem matching, entropy of answer clusters instead of NLI-based entropy, no p(True)). It included approximate AUROC values for probability-based and sampling-based signals and their point differences (sampling minus probability between -0.004 and -0.020).
- Sampling parameters were chosen on 100 of those 300 questions by the share of degenerate samples. AUROC was not used. No configuration met the pre-registered threshold; configuration B was chosen outside the rule (see `src/sampling_params.md`).

The comparator, the margin and the decision rules below were set with this information available. They were not selected by comparing AUROC values on the main-run data. The probability comparator was chosen as the more demanding of two candidates, with the stage 0a estimate in view.

## 3. Labels

The positive class is an error of the greedy answer. Correctness is determined by `match_lemma` in `src/match.py` in its frozen version. The matching protocol is not changed. Known limitations of the number and date rules (at most 8 of 300 questions at stage 0a; 26 of 1920 questions in the main run by pair counts) are recorded in `src/core_signals.md`. A corrected matching function may be added later as a robustness analysis in a separate row of results. It does not replace the main figures.

## 4. Signals

Core signals:

1. Probability comparator: sum of token log-probabilities of the greedy answer (the unnormalised sequence log-probability, equivalent to maximum sequence probability). The mean token log-probability is reported as a sensitivity analysis and is not part of the family of comparisons. Perplexity is a monotone transform of the mean and yields the same AUROC; it is not counted separately. The literature uses several single-pass probability scores (sum of token log-probabilities, length-normalised mean, mean token entropy) and names no single standard (Vashurin et al., 2025; Fadeeva et al., 2024; Alfarano et al., 2026; Kyriakou et al., 2026; Zhou et al., 2025; in Kuhn et al., 2023 the entropy baselines are computed from the same samples as semantic entropy). The sum was selected as the primary comparator because it is the more demanding of the two candidates: in the stage 0a estimate described in section 2 it scored slightly higher than the mean. The choice was made before the main-run evaluation.
2. Self-consistency: one minus the share of the largest group of samples, groups formed by lemma matching.
3. Semantic entropy: clusters of the 10 samples from NLI verdicts with the `qa` input (question plus answer); entropy of the cluster frequencies (discrete semantic entropy). The variant weighted by sample probabilities is computed as a sensitivity analysis and is not part of the family of comparisons.

Extensions run separately: p(True), verbalized confidence. Baselines: answer length, max-softmax probability.

## 5. Primary hypothesis H3

H3: at least one sampling signal (self-consistency, semantic entropy) separates correct answers from errors by AUROC not worse than the probability comparator.

Family of comparisons (m = 2): self-consistency versus comparator; semantic entropy versus comparator. For each, the difference is AUROC(sampling) minus AUROC(comparator).

Estimation: paired bootstrap over questions, the same resample for all signals, 10 000 resamples, fixed seed, percentile intervals. AUROC treats ties as 0.5.

Decision, non-inferiority margin 0.03, Bonferroni correction for m = 2: each comparison is judged at the level of a two-sided 95% interval (one-sided 2.5%), tested against the null "difference at most -0.03".

- A comparison is non-inferior if the lower limit of its 95% interval is at least -0.03.
- A comparison is inferior if the upper limit of its 95% interval is below -0.03.
- H3 holds if at least one of the two comparisons is non-inferior.
- Otherwise the outcome is reported as "not established within ±0.03", with the interval. No conclusion of equivalence is drawn from this outcome. The question of cost-effectiveness is then assessed through the cost axis (section 7).
- Intervals at the 90% level (the second step of a Holm procedure) may be reported as an additional, exploratory result. They do not enter the decision.

The margin of 0.03 is not changed after the main-run results are seen. Differences in AUROC below about 0.02-0.035 at n of about 2000 are not interpreted as a ranking of signals.

## 6. Secondary metrics

AUPRC with the base rate of errors; risk-coverage curves and AURC, tie-aware for discrete signals (the bounds for the best and worst order within ties are reported); accuracy at coverage 20%, 50% and 80%; Brier score and ECE only for quantities that are probabilities, after calibration fitted by cross-validation over questions. H1 and H2 remain auxiliary and are assessed qualitatively.

## 7. Cost axis

- AUROC of each sampling signal as a function of the number of samples K = 1…10. For K < 10, 20 random subsets of K samples per question without replacement, fixed seed; the mean over subsets is reported.
- Combination of cheap signals (sum of token log-probabilities of the greedy answer, max-softmax probability, answer length): logistic regression, 5-fold cross-validation over questions, fixed seed. The combination is compared with the best sampling signal by the same criterion (margin 0.03).

## 8. Special cases

- The 42 greedy answers without eos (truncated at 16 tokens) stay in the analysis. Sensitivity: results recomputed without them.
- Degenerate samples stay in the analysis. Sensitivity: results recomputed with degenerate samples removed (the definition of the sampling-parameter stage).
- An empty sample (question 309) forms a separate group and a separate cluster.
- If semantic entropy is undefined for a question, the question is dropped only from comparisons that involve it; the number of such questions is reported.

## 9. Checks before any AUROC is computed

- Semantic entropy is finite on all 1920 questions at configuration B.
- Agreement of NLI verdicts with lemma grouping on the samples of the main run, using the same procedure as at stage 0a. This check does not use AUROC. A value much worse than at stage 0a (T = 1.0) is reported as a limitation. The NLI input stays `qa`.

## 10. Amendments

### 2026-10-06, removal of max-softmax probability

Max-softmax probability is removed from the baselines (section 4) and from the combination of cheap signals (section 7). Under the definition of the maximum sequence probability used in LM-Polygraph (MSP) it is a monotone function of the sum of token log-probabilities of the greedy answer, so it would duplicate the primary comparator and add nothing to the combination. The baseline is answer length only. The combination in section 7 is logistic regression on the sum of token log-probabilities and answer length. No signal had been evaluated against correctness when this amendment was made. The family of comparisons, the margin and the decision rules are unchanged.

### 2026-10-07, status date

The status date in the header was changed from 2026-10-05 to 2026-10-06 when the amendment of 2026-10-06 was committed. The first version of this file was committed on 2026-10-05 (commit a263ca5). No signal had been evaluated against correctness when either version was committed.

### 2026-10-09, stability of the H3 differences to the choice of samples (sensitivity analysis)
 
This amendment is made after the results of sections 5 and 7 were computed and seen (tag `main-results-v1`). It adds a sensitivity analysis. It does not change the family of comparisons, the margin, the decision rules or the H3 outcome already reported.
 
Reason. The bootstrap in section 5 resamples questions and does not cover the randomness of sampling: all signals come from one set of 10 samples drawn with one seed. Both H3 differences lie close to the margin (-0.037 for self-consistency and for semantic entropy, margin -0.03).
 
Procedure. The subsets of 9 of the 10 samples per question from section 7 are reused (K = 9, 20 subsets, the same seed and procedure). For each subset, self-consistency is recomputed from lemma groups and semantic entropy from NLI clusters of that subset, with the same grouping and clustering procedures as for K = 10 and the existing NLI verdicts (no new NLI calls). The comparator does not depend on samples and is not recomputed. For each subset and each sampling signal the difference AUROC(sampling) minus AUROC(comparator) on all 1920 questions is computed. No bootstrap is run per subset.
 
Reported: for each sampling signal, the standard deviation, minimum and maximum of the difference over the 20 subsets, the mean, and the number of subsets with a difference above -0.03 (descriptive only).
 
Decision rule, fixed before the computation. The bootstrap standard error of each H3 difference is taken as the width of its 95% interval divided by 3.92: 0.022 / 3.92 ≈ 0.0056 for self-consistency and 0.027 / 3.92 ≈ 0.0069 for semantic entropy.
 
- If for both sampling signals the standard deviation over subsets is below half of this standard error (below 0.0028 and 0.0034), sampling randomness is small compared with the variability over questions. The result is reported as a limitation and no further runs are made.
- Otherwise a second set of 10 samples with a different seed on all 1920 questions is considered (about 4-4.5 GPU hours). The decision to run it, and its analysis, are recorded in a separate amendment before the run.
The threshold of one half means that adding the subset variance to the bootstrap variance widens the interval by at most about 12%.
 
Limitations of this check. Subsets of 9 drawn from the same 10 samples share at least 8 samples, so their spread is a lower bound on the variability under a new seed. The check uses K = 9, while the H3 decision uses K = 10.
 
Outputs: the script in `src/` and the results in `results/main/`, committed after this amendment.

### 2026-11-15, subsets fixed for the next stage

This amendment is made after the results of sections 5 and 7 were seen (tag `main-results-v1`). It fixes three question subsets before any of them is used. `src/freeze_subsets.py` draws them from the 1920 uids of the main run without reading labels or signals, each with its own seed, and writes them to `data/subsets/`. The family of comparisons, the margin, the decision rules and the reported H3 outcome are unchanged.

1. Manual check of the automatic labels: 200 uids (seed 20261115). For each, the greedy answer is labelled by hand as correct or wrong and recorded next to the automatic label (`results/manual_check_200.csv`, built by `src/manual_check_table.py`). Reported: the share of disagreements with its interval, and the disagreements by direction (correct marked wrong, wrong marked correct). This check is done before the second model.
2. Split for the abstention threshold: 960 calibration and 960 holdout uids (seed 20261116). The threshold is chosen on the calibration part only; the holdout part is used once, to report the error rate among accepted answers and the coverage at that threshold. The selection criterion is recorded in a separate amendment before the threshold is computed.
3. Check that the H3 conclusion does not depend on configuration B: 500 uids (seed 20261117). Ten samples per question are generated with configuration A (T = 1.0, top_k = 0, top_p = 1.0), the same prompt, model, quantisation and `max_new_tokens`. The comparator uses the greedy answer and is not regenerated. On these 500 uids, the differences AUROC(sampling) minus AUROC(comparator) for self-consistency and semantic entropy are computed under A and under B with the paired bootstrap of section 5. The conclusion holds if, for each sampling signal, the difference has the same sign under A and B and the same outcome under the rules of section 5. If under A the 95% interval contains zero while under B on all 1920 questions it does not, A is generated for the remaining 1420 questions and the comparison is repeated on 1920.

### 2026-11-17, change of the main matching rule after manual check

This amendment deviates from section 3 of the registered plan. The plan stated that the matching protocol is not changed and that any corrected matching function would be added only as a robustness analysis in a separate row, without replacing the main figures. The deviation is made on the recommendation of the scientific consultant (V. Borisov, 2026-11-17) and is recorded here with reason and reference before any recomputation.

Reason. A blind manual check of 200 answers (subset seed 20261115, committed before labelling; 8 disputed excluded) found 22/192 = 11.5% [7.7; 16.7%] disagreements with the frozen v1 rule (`src/match.py`), 18 of them one-directional (correct answers marked wrong). Causes: answer_text of RuBQ not used as a reference (4 cases); mixed-alphabet answers (5 cases); less-precise correct answers (9 cases). On these labels a second model and an abstention threshold would inherit a systematic bias.

Change. The main-run labels are recomputed with a new matching rule (`src/match_192.py`, formulated in `src/match_192.md`). The new rule adds answer_text to the reference set, maps Latin homoglyphs to Cyrillic (with a c->k fallback variant), and treats less-precise date answers (e.g. a century word for a year) as errors in the main variant; a soft variant (century grant, +-0.5% quantity tolerance, token containment) is kept as a sensitivity row. Bare years off by one are never granted.

The v1 labels (tag `main-results-v1`) are retained and will be reported as a sensitivity row. Recomputed results will be committed under a new tag. The H3 protocol, margin 0.03, and bootstrap settings are unchanged. A second blind check on ~100 fresh answers (outside the first subset, seed 20261118) will validate the new rule before the recomputed numbers are used downstream.

### 2026-12-08, record of the approved matching-rule recount and fresh validation

This entry documents the decision of 2026-11-30 and the experiments completed on 2026-12-06 and 2026-12-07. It is retrospective documentation, not a pre-registration of the completed experiments.

The validation harness was corrected on 2026-11-27 to use the canonical `q_kind` and the specified reference set (`gold_strings` plus non-empty `answer_text`). The `correct_v2` function was not changed. The scientific consultant approved the recount on 2026-11-30 and requested that the rule and harness remain frozen at commit `8cd529b1334673b4a9e1f7282fe908929ab5002a`. The earlier 192 and 100 checks are treated as development checks; the latter included a non-blind revision of disagreements and is not the primary validation estimate.

The official recount on 1920 questions was completed on 2026-12-06 with the frozen rule, the existing generations and NLI verdicts, and the pinned RuBQ revision `fade3eae6a4807c35b19cfce20dfa805fc8c0cdf`. The positive class remains greedy-answer error. The primary labels now use strict `correct_v2`; the original v1 results are retained under `main-results-v1`. The comparator, signal definitions, family of comparisons, margin 0.03 and bootstrap decision rules remain unchanged. The recount changed 56 labels relative to v1. H3 remains not established within ±0.03. Results and provenance are recorded in `results/main_v2/` and `src/main_results_v2.md` (commit `82d6bcc`).

A fresh sample of 100 questions was frozen on 2026-12-06 (seed 20261206), sampled without replacement from the 1620 questions outside the two earlier manual-check subsets. Manual correctness was judged by meaning, without viewing automatic labels, with AI consultation and selective external-source checks. The final manual labels were fixed before automatic evaluation on 2026-12-07. The primary estimate uses 98 defined labels (43 correct, 55 incorrect); all four assignments of the two uncertain labels are reported as sensitivity analyses on 100 questions. Strict v2 disagrees on 6/98 (95% Wilson interval 2.84–12.72%), with 0/55 false accepts and 6/43 false rejects. The v1 and soft variants are comparative results. No rule or manual label is changed in response to this evaluation. Materials are in `results/blind_100/` (commit `947aff6`); the original evaluation protocol is preserved there.

The detailed annotation guidelines in `docs/annotation_guidelines.md` are a subsequent clarification for future annotation, not a retroactive change to the completed validation. The remaining threshold and configuration-A procedures in the 2026-11-15 amendment are not changed by this entry.
