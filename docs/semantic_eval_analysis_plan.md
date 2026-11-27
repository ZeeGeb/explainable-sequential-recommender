# Semantic Claim Evaluation — Pre-Registered Analysis Plan

Frozen before inspecting full-dataset results, per external methodological
review (2026). Documents hypotheses and statistical procedure only —
implementation is deferred until after the pilot, full run, and human
validation (extraction recall + judge accuracy) are complete, so the
analysis is not shaped by which results look most favorable.

## Status of this comparison

V2 (the USER EVIDENCE / TARGET EVIDENCE prompt separation) was developed
*after* inspecting V1's failures (bare item-ID history, no retrieved-review
separation). The V1→V2 comparison below is therefore a **diagnostically
motivated follow-up comparison**, not an independent confirmatory
experiment — it should be described and interpreted as such in the thesis,
not framed as a pre-registered trial that happened to validate the fix that
motivated it.

## Primary comparison

- **Models/variant**: GPT-4o-mini, `attribution_retrieval` (v1) vs.
  `attribution_retrieval_v2` (v2).
- **Primary outcomes**:
  1. Semantic groundedness, `G_semantic` (prompt view — `G_prompt`, since
     the question is whether V2's prompt redesign improved what the
     generator was actually shown, not whether the underlying facts
     changed).
  2. Unsupported personalization rate, `UPR_pooled` (prompt view).
- **Paired unit**: the user–recommendation case (one `user_id` within this
  model/variant), matched V1↔V2 by `user_id`. Both arms come from the same
  100 dev users, so every comparison is paired, not independent-samples.
- **Confidence intervals**: paired bootstrap (resample users with
  replacement, 10,000 resamples), reported as 95% CI on the paired
  difference (`V2 − V1`) for each primary outcome.
- **Binary outcomes**: for any binary per-case outcome derived from these
  metrics (e.g. "case has ≥1 unsupported personalization claim", used for
  `UER`), use McNemar's test on the paired 2×2 table (V1 unsupported ×
  V2 unsupported), not an unpaired chi-square.
- **Significance threshold**: two-sided α = 0.05 on the Holm-corrected
  p-value (see Multiplicity below).

## Secondary comparisons

All of the following are exploratory/secondary — reported with effect
sizes and CIs, not used to overturn the primary conclusion, and not
included in the Holm family below (see Multiplicity):

- V1 vs. V2 for the other two real generators (flan-t5-small, flan-t5-base),
  same outcomes, same paired-bootstrap procedure.
- `retrieval_only` vs. `attribution_retrieval` (same version), for each of
  the three real generators — tests whether attribution-guided retrieval
  adds anything over retrieval alone, holding the prompt format fixed.
- GPT-2 is reported descriptively only (explanation validity rate,
  claim-type counts) — its near-total `ok_no_claims`/rule-list-continuation
  failure mode (see `src/eval/semantic/metrics.py`'s
  `explanation_validity_rate`) means it has too few evaluable claims for a
  paired statistical comparison to be meaningful; do not force a p-value
  onto it.

## Multiplicity adjustment

Holm–Bonferroni correction applied within the **primary comparison family
only**: the 2 primary outcomes (`G_prompt`, `UPR_pooled`) × 1 primary
comparison (GPT-4o-mini, attribution_retrieval, V1 vs V2) = 2 tests in the
family. Secondary comparisons are reported unadjusted, explicitly labeled
exploratory, and not used to claim a confirmed effect on their own.

## Preconditions before running any of this

1. Extraction-recall validation (`validate_extraction.py`) must show
   recall ≥ 0.8, or the semantic metrics feeding these tests are themselves
   flagged exploratory (per that script's own warning).
2. Judge-accuracy validation (`validate_judge.py`, both stratified and
   representative samples) must be reviewed and judged adequate before the
   full-dataset numbers are treated as more than exploratory — there is no
   single hard cutoff; this is a judgment call made from the confusion
   matrix and per-class F1, documented in the thesis text at the time.
3. Only once both of the above are satisfied do the comparisons above get
   implemented (new code, not yet written) and run against
   `results/semantic_eval/semantic_metrics.json`.

## What is explicitly NOT part of this plan

No new models, no retrieval pipeline changes, no additional evaluation
dimensions beyond what `src/eval/semantic/` already computes
(`G_semantic`/`H_semantic`/`R_contradiction`, `UPR`/`PCR`/`UER`/`UER_all`,
`explanation_validity_rate`, `ig_reference_alignment_rate`). This plan
governs how the existing metrics get compared, not what gets measured.
