# Evaluation Methodology — Full Documentation

This document explains the logic behind every evaluation component in this
thesis: what question each one answers, why it was designed the way it was,
exactly how each metric is calculated, and how the pieces connect to the
thesis's central objective. It is written to be read top-to-bottom as the
methodology narrative, and to double as a lookup reference for exact metric
definitions.

Companion documents: `docs/semantic_eval_analysis_plan.md` (the pre-registered
statistical plan for the semantic-grounding comparison, referenced in
Section 3), `docs/annotation_policy.md` (human-annotation conventions).
Companion data artifact: `results/summary/thesis_evaluation_consolidation.xlsx`
(every number below, in spreadsheet form, with source provenance per figure).

---

## 0. The thesis objective, stated precisely

The thesis builds an **attribution-guided, retrieval-augmented explainable
sequential recommender**: a SASRec-based recommendation model, paired with an
LLM that generates natural-language explanations for each recommendation. The
central design idea is that Integrated Gradients (IG) attribution — which
identifies *which past interactions the model itself weighted most heavily*
when producing a recommendation — can be used to guide what evidence gets
retrieved and surfaced in the explanation, rather than retrieving evidence by
similarity alone.

The thesis's claim is conditional and specific, and the whole evaluation
framework exists to test it honestly rather than confirm it by construction:

> Does guiding evidence retrieval with IG attribution produce explanations
> that more often cite a **specific, identifiable, real historical
> interaction**, and does that cited interaction **actually and
> demonstrably influence** the model's recommendation — compared to
> retrieval without attribution guidance?

This splits into two properties that are **conceptually distinct and must be
measured separately**, which is the single most important methodological
thread running through everything below:

- **Groundedness** — are the explanation's factual claims textually
  supported by real evidence, as opposed to hallucinated? (Section 3)
- **Faithfulness** — does the evidence the explanation points to *actually
  drive* the model's decision, as opposed to being a plausible-sounding but
  causally irrelevant post-hoc story? (Sections 5–8)

A system can be grounded without being faithful (every claim is textually
true, but none of it is why the model actually recommended the item), and in
principle faithful without reading as grounded (the true cause is cited but
phrased vaguely). The evaluation is structured so neither gets to stand in
for the other.

---

## 1. Why recommendation performance comes first

Explainability is evaluated on top of a recommender. If the recommender
itself is not learning meaningful sequential structure, nothing downstream
about "faithful attribution" means anything — IG would just be attributing
against noise. So before any explanation is trusted, the underlying SASRec
model has to be shown to actually out-perform trivial baselines.

**Metrics** (`src/eval/ranking.py`), standard for next-item sequential
recommendation, all at cutoff K=10:

- **Recall@K** — fraction of test cases where the true next item appears
  in the top-K ranked list.
- **NDCG@K** (Normalized Discounted Cumulative Gain) — like Recall@K, but
  weights a hit by `1/log2(rank+1)`, so a correct item ranked 1st counts
  more than one ranked 9th.
- **MRR@K** (Mean Reciprocal Rank) — mean of `1/rank` of the true item
  when it appears in the top-K, else 0.
- **HitRate@K** — identical to Recall@K under the single-true-item
  next-item setup used here (kept as a separate name because it's the
  metric name used in the original SASRec paper's evaluation protocol).

**Evaluation protocol**: `evaluate_sasrec_sampled()` follows the original
SASRec paper's sampled-negative protocol (rank the true next item against
100 sampled negatives, not the full catalog) — this is the standard this
model family is normally benchmarked against, so results are comparable to
published numbers, not an ad-hoc protocol invented for this thesis.

**Baselines**: a popularity recommender (rank items by global interaction
frequency — the standard "can you beat doing literally nothing
personalized" floor) and BERT4Rec (a non-causal, bidirectional sequential
baseline, for context on how much the causal/directional choice in SASRec
matters). Popularity was run across 5 seeds (deterministic model, so
variance is reported but trivially zero); SASRec's full-config run is
pending reconciliation (see the workbook's Recommendation Performance
sheet) — note explicitly that a single-seed point estimate for SASRec
carries no variance information, even though the *direction* of the result
(SASRec ≫ popularity) is not in doubt given the size of the gap
(Recall@10 ≈ 0.36 vs ≈ 0.01).

---

## 2. Explanation generation setup (what's being compared)

Four explanation **variants**, each giving the LLM progressively more
structured evidence:

- `none` — no retrieved evidence at all (sanity-check floor).
- `raw_history` — the user's raw interaction history, unfiltered.
- `retrieval_only` — evidence retrieved by semantic similarity to the
  target item and user history, with no attribution signal.
- `attribution_retrieval` — the same retrieval, but weighted/filtered
  using IG's attribution over the user's history, so evidence the model
  itself weighted heavily is preferentially surfaced.

The core arm comparison for every faithfulness experiment (2–4) is
**`retrieval_only_v2` vs. `attribution_retrieval_v2`** — holding the prompt
format fixed (both on the frozen "v2" prompt, see Section 3) so that any
difference is attributable to *which evidence was retrieved*, not to how
the prompt was written.

Two **prompt versions** exist (`v1`, `v2`) because the user-evidence /
target-evidence prompt separation in v2 was a diagnostic fix developed
*after* inspecting v1's failures (bare item-ID history, no distinction
between evidence about the user vs. evidence about the target item) — this
is documented explicitly in `docs/semantic_eval_analysis_plan.md` as a
diagnostically-motivated follow-up, not a pre-registered independent trial,
specifically so the v1→v2 comparison (Section 3) isn't later over-claimed
as confirmatory.

Explanations were generated across multiple LLM backends (GPT-4o-mini,
flan-t5-base, flan-t5-small, GPT-2) to check whether findings are specific
to one generator. **GPT-4o-mini is the primary/frozen model** for every
headline statistical claim in this thesis; the others are reported as
secondary/exploratory (Section 3) because several of them (notably GPT-2)
produce too few evaluable claims for a paired statistical test to be
meaningful at all.

---

## 3. Semantic grounding evaluation ("Analysis A")

### 3.1 Why this exists, and why it isn't the main event

Before asking whether an explanation is *faithful* (Sections 5–8), it has
to first be asked whether it is *true* — whether its individual factual
claims are supported by retrievable evidence rather than invented. This is
a **necessary but not sufficient** condition: an explanation can cite only
true facts about the user and item and still not describe the actual reason
the model recommended the item (that gap is exactly what Experiment 4
tests). Semantic grounding is therefore evaluated first and kept
conceptually separate from everything that follows.

### 3.2 Claim extraction and judging

Each generated explanation is decomposed into individual **claims** by an
LLM judge, each tagged with a `claim_type`:

- `target_product` — a claim about the recommended item itself.
- `user_history` — a claim about what the user has previously interacted
  with.
- `user_preference` — a claim about an inferred user preference/taste.
- `causal_connection` — a claim that explicitly links a *specific* past
  interaction to *why* the current item was recommended. This is the
  claim type Experiments 2 and 4 care about, because it's the only type
  that makes a falsifiable causal assertion at all.
- `other` — everything else (boilerplate, hedging, etc.), not evaluated
  for support.

Each claim is judged (Rule-7 judge, the frozen/current judge version — see
the standing note on judge temperature-0 variability, Section 3.5) as
`supported`, `insufficient` (evidence doesn't confirm or deny it),
`contradicted`, or `unverifiable` (for `other`-type claims).

Claims are judged under **two separate views**, kept as two separate
metric families rather than merged, because they answer different
questions:

- **`record` view** — is the claim consistent with the full underlying
  evidence record (everything retrieved/known), regardless of what the
  generator actually saw?
- **`prompt` view** — is the claim consistent with *only what was actually
  shown to the generator in its prompt*? This is the one that matters for
  "did the LLM hallucinate given what it had," which is what a prompt
  redesign (v1→v2) should actually move — hence Analysis A's primary
  metrics are explicitly the **prompt-view** metrics (`G_prompt`, not
  `G_record`).

### 3.3 Metric definitions

Let `n_supported`, `n_insufficient`, `n_contradicted`, `n_unverifiable` be
claim counts for a given model/variant/version, and `n_evaluable =
n_supported + n_insufficient + n_contradicted` (excludes `unverifiable`
claims, which aren't fact-checkable at all).

- **`G_semantic` (groundedness)** = `n_supported / n_evaluable` — fraction
  of fact-checkable claims that are actually supported.
- **`H_semantic`** = `1 − G_semantic` (the insufficient+contradicted
  complement) — reported for symmetry, not used as a separate inferential
  target.
- **`R_contradiction`** = `n_contradicted / n_evaluable` — outright factual
  errors, kept separate from "insufficient" because a contradiction is a
  much more serious failure than an unverifiable-but-plausible claim.
- **`UPR` (Unsupported Personalization Rate)** — restricted to
  *personalization* claim types (`user_history`, `user_preference`,
  `causal_connection` — i.e. claims that specifically assert something
  about *this* user, not generic product description). Two aggregations,
  **both reported, never substituted for each other**:
  - **`UPR_pooled`** = `n_unsupported_personalization_claims /
    n_verifiable_personalization_claims`, pooled across *all* claims from
    *all* explanations — the correct denominator for "of all the
    personalization claims made, what fraction are unsupported."
  - **`UPR_averaged`** — averaged per-explanation first, then across
    explanations — weights each *explanation* equally regardless of how
    many personalization claims it happens to contain. Reported alongside
    `UPR_pooled` specifically because the two can diverge if claim-count
    correlates with support rate, and collapsing them into one number
    would hide that.
- **`PCR`** (Personalization Claim Rate) = fraction of explanations that
  contain at least one personalization claim at all — a coverage measure,
  independent of whether those claims are correct.
- **`UER`** (Unsupported Explanation Rate) — fraction of *explanations*
  (not claims) containing at least one unsupported personalization claim;
  a binary per-explanation outcome, which is why its arm comparison uses
  **McNemar's test**, not a difference-in-means (Section 3.4).

### 3.4 Statistical procedure (why paired, why bootstrap, why Holm)

Full detail in `docs/semantic_eval_analysis_plan.md`; summarized here
because the same discipline is reused in every later experiment:

- **Paired, not independent-samples**: every comparison (v1 vs v2, or
  `retrieval_only` vs `attribution_retrieval`) is over the *same* 100 dev
  users, so the correct test resamples **users**, not claims — an
  independent-samples test would be wrong here and would understate
  variance by ignoring the pairing.
- **Paired bootstrap** (10,000 resamples, fixed seed): resample users with
  replacement, recompute the *pooled* metric (not an average of per-user
  ratios) on each resample, and take the 2.5th/97.5th percentile of the
  resulting distribution of differences as the 95% CI. Pooled recomputation
  per resample (rather than averaging precomputed per-user values) matters
  because `UPR_pooled`'s pooled aggregation only makes sense as "sum over
  this resample's claims," not as "average of per-user rates."
- **A pre-declared 2-test primary family** (`G_prompt`, `UPR_pooled`, for
  the single pre-specified GPT-4o-mini v1-vs-v2 comparison) gets
  **Holm–Bonferroni correction**. Every other comparison (other generators,
  other arm pairs) is reported as **secondary/exploratory with an
  unadjusted CI** — explicitly not used to overturn or qualify the primary
  conclusion, and not pretending to be confirmatory.
- **McNemar's test** is used *only* for genuinely binary paired outcomes
  (e.g. `UER`'s "does this explanation have ≥1 unsupported claim, yes/no");
  it is supplementary and sits **outside** the Holm family because it
  tests a related but distinct question from the continuous-rate metrics.
- Before trusting any bootstrap output, the pipeline was verified three
  ways: (1) exact reproduction of a stored reference value from the raw
  claims file, (2) Holm arithmetic checked against a hand-computable
  synthetic case, (3) McNemar arithmetic checked the same way. This
  verify-before-trust step is repeated for every later experiment that
  reuses this same bootstrap/McNemar machinery (Experiment 3, Experiment 4
  Question A).

### 3.5 Results and what they mean

**Primary (GPT-4o-mini, `attribution_retrieval` v1 → v2, Holm-corrected)**:

| Metric | v1 | v2 | Diff | 95% CI | Holm p |
|---|---|---|---|---|---|
| `G_prompt` | 0.378 | 0.653 | **+0.275** | [0.232, 0.318] | <0.0001 |
| `UPR_pooled` | 0.979 | 0.426 | **−0.553** | [−0.588, −0.518] | <0.0001 |

The v2 prompt redesign (separating user-evidence from target-evidence)
produced a large, statistically decisive improvement in both groundedness
and unsupported-claim rate. This validates the prompt fix empirically
rather than just by inspection, and **freezes v2 as the prompt used for
every subsequent experiment** — this is why Experiments 2–4 all compare
`retrieval_only_v2` vs. `attribution_retrieval_v2`, never v1.

**Secondary (GPT-4o-mini, `retrieval_only_v2` vs. `attribution_retrieval_v2`
— the actual thesis-central arm comparison, unadjusted/exploratory here)**:

| Metric | retrieval_only_v2 | attribution_retrieval_v2 | Diff | 95% CI |
|---|---|---|---|---|
| `G_prompt` | 0.662 | 0.653 | −0.009 | [−0.047, 0.029] |
| `UPR_pooled` | 0.424 | 0.426 | +0.002 | [−0.041, 0.045] |

**This is an important negative result, not a null result to explain
away**: the two arms are statistically indistinguishable on semantic
grounding. This makes sense once the two properties are kept conceptually
separate (Section 0) — grounding/contradiction rates are mostly a function
of the shared v2 prompt structure and the judge, not of which evidence was
retrieved. **The thesis's differentiator between the two arms is not
grounding — it's traceability and faithfulness, which is exactly what
Experiments 2–4 exist to measure.** If Analysis A had shown a difference
here too, it would actually complicate the story (is it grounding or
faithfulness driving the effect?); the fact that grounding is flat and
faithfulness/traceability (Section 8) is not is a cleaner result.

---

## 4. Why groundedness isn't enough — motivating Experiments 1–4

A textually-supported claim is not the same as a causally-true one. An LLM
can write "this was recommended because of your interest in X" where X is
genuinely something the user engaged with (so the claim is *grounded*)
without X being anything the recommender *actually used* to produce this
particular recommendation (so the claim is not *faithful*). This
post-hoc-rationalization risk is well documented in the explainability
literature for free-text LLM explanations, and is exactly the gap this
thesis's attribution-guidance idea is meant to close — so it has to be
tested directly, not assumed away.

Testing faithfulness requires four separate, increasingly direct checks,
each closing a different possible failure mode of the one before it:

1. **Is the attribution mechanism itself numerically sound?** (Experiment 1)
   If IG is buggy or unstable, nothing built on top of it means anything.
2. **Do explanations' cited interactions line up with what IG says is
   influential?** (Experiment 2) Textual/attribution alignment — necessary
   for faithfulness, but alignment alone doesn't prove the IG-identified
   item actually matters causally (IG's own attribution could itself be
   decorative rather than causal, which is exactly what #3 checks).
3. **Do IG's top-attributed items actually move the model's score when
   removed?** (Experiment 3) Tests IG's *causal* validity directly, via
   intervention, independent of what any explanation says.
4. **Do the explanations' own cited historical interactions — traced all
   the way through to a verified position in the real model input — move
   the score when removed?** (Experiment 4) The most direct test of
   faithfulness as it's normally defined: does the explanation's claimed
   reason verifiably drive the model's behavior?

A clean positive result at every one of these four levels would be the
strongest possible faithfulness claim. As the results below show, the
actual picture is more interesting: steps 1–3 and the traceability half of
step 4 come back strongly positive, while step 4's *behavioural* half comes
back genuinely inconclusive — and the thesis treats that as a real finding
("identifying influential inputs and communicating faithful explanations
are distinct challenges"), not a result to paper over.

---

## 5. Experiment 1 — IG numerical validation

### 5.1 Why this has to come first

Captum's Integrated Gradients needs a continuous, differentiable input —
but SASRec's input is a sequence of discrete item IDs. `attribution.py`
works around this by hand-building the input embeddings
(`item_emb × sqrt(emb_dim) + pos_emb(positions)`) and interpolating in
embedding space, rather than calling the model's own `log2feats()`. This
hand-built path is a **manually duplicated copy** of the model's own first
step — if the two were ever edited independently, IG could silently start
attributing against a different computation than the one the model
actually runs, and nothing downstream would catch it. Experiment 1 exists
to catch exactly that failure mode, plus three others, before any
attribution number is trusted.

### 5.2 The four checks, what they test, and why they're defined this way

1. **Convergence delta (completeness axiom)**. IG's own mathematical
   guarantee is `sum(attributions) ≈ F(real_input) − F(baseline)`. Captum
   computes this on every call but `attribution.py`'s production code
   discards it; this audit keeps it, and *independently* recomputes
   `F(real_input) − F(baseline)` via two direct forward passes (rather
   than trusting Captum's self-reported delta blindly). Reported as
   **mean of |relative delta|** (`|delta| / |real_score|`, averaged across
   users) rather than the signed mean — the signed mean cancels toward
   zero because deltas are sometimes positive and sometimes negative, which
   would misleadingly look like near-perfect convergence on average even
   if individual cases have real numerical slack.
2. **Step-count / top-3 stability**. Every config in this project fixes
   `ig_steps=32`; this checks whether that under-converged setting still
   gives the *same top-3 ranking* as a much larger step count (128). This
   is the practically relevant question because this thesis only ever
   consumes the **top-3 ranking**, never raw attribution magnitudes, so
   ranking stability matters more than tight numeric completeness.
3. **Signed vs. magnitude attribution**. Production ranking sums `|attribution|`
   across embedding dimensions per position (the "magnitude" convention).
   A position whose embedding dimensions have large *offsetting*
   positive/negative components would rank as "influential" under this
   convention even though its *net* effect on the score is near zero. This
   check recomputes a **signed** sum (no absolute value) over the identical
   per-dimension attribution tensor and reports how often the two
   conventions' top-3 sets disagree (Jaccard overlap). This does not
   establish which convention is "more correct" — it surfaces the
   disagreement as a finding to interpret, which is why Experiment 3 later
   tests *both* conventions as separate conditions rather than picking one.
4. **Embedding-reconstruction fidelity + padding correctness + history-
   truncation sensitivity** — three previously-conflated checks, now kept
   separate because they test different things:
   - *Reconstruction fidelity*: does `ExplainedSASRec.forward()` on the
     hand-built embeddings produce the **exact same score** as the real
     model's `score_items()` on raw integer IDs? If not, IG is silently
     attributing against a different computation (Section 5.1's risk).
   - *Padding correctness*: do padding positions receive ~0 raw
     attribution before being masked out of top-m selection, as they
     should?
   - *History-truncation sensitivity* — explicitly **not** an invariance
     test (an earlier framing called this "padding invariance," which was
     corrected): truncating a user's history **deliberately changes what
     the model can see**, so attribution shifting on the shared tail of
     real items is *expected* under a causal-attention architecture (later
     positions' representations legitimately depend on everything before
     them), not a defect. The target-score change and the shared-tail
     attribution change are reported as two separate descriptive
     quantities that measure different things, with no claim that one
     should be proportionate to the other.

### 5.3 Results (verified against `results/ig_audit/ig_audit.jsonl`, n=100)

| Check | Result |
|---|---|
| Target-item consistency | 100/100 |
| Embedding-reconstruction gap | 0 (exact, all 100) |
| Convergence delta, 32 steps | 1.836% (mean \|relative delta\|) |
| Convergence delta, 128 steps | 0.428% |
| Top-3 stability (32 vs 128 steps) | 100% (Jaccard = 1.0, all 100 users) |
| Signed-vs-magnitude top-3 Jaccard | 0.822 (mean) |
| Signed distribution of top-3-magnitude picks | 45.7% positive / 28.7% negative / 25.7% near-zero |
| History-truncation sensitivity coverage | **n = 2/100 only** — most dev users don't have enough real history length for a meaningful truncation; report this sample size explicitly rather than implying full coverage |

**Interpretation**: the mechanism is sound (checks 1, 2, 4a, 4b are clean),
but check 3 matters a great deal for how to read everything after it:
signed and magnitude only agree on 82% of top-3 picks, and *fewer than
half* (45.7%) of the items magnitude ranks as most influential actually
push the score in a positive direction. This is exactly why Experiment 3
runs magnitude and signed as **separate conditions** rather than treating
"IG's top-3" as one unambiguous thing.

---

## 6. Experiment 2 — IG-reference alignment

### 6.1 What question this answers

Given that IG is numerically sound (Experiment 1), does an explanation's
**textually cited** historical interaction actually correspond to an item
IG itself ranked as influential? This is tested independently of running
any counterfactual — it's a textual/attribution alignment check, a
necessary condition for faithfulness that's cheaper to compute and useful
as a diagnostic before the more expensive intervention-based tests
(Experiments 3–4).

### 6.2 Key methodological choices and why

- **Resolve claims against the user's FULL true history**
  (`evidence_index.raw_history_texts`), never the variant-conditional
  `user_evidence_record` the explanation happened to be generated from.
  Resolving against the conditional record would bias the alignment check
  toward whatever was retrieved for that specific variant, rather than
  testing against ground truth.
- **`uniquely_resolvable_items()`** — a claim only counts as resolved if it
  matches a token that is *not* shared by any other item in the same pool.
  This is stricter than "has any non-generic token," specifically because
  a looser definition was found (by direct inspection of real output) to
  spuriously resolve against common marketing/category words.
- **Resolution is independent of the judge's `cited_item_id`** — the judge
  could itself be wrong or imprecise about which item a claim refers to,
  so an independent text-based resolver is used and separately compared
  against the judge (`resolver-vs-judge agreement`) rather than trusted
  blindly.
- **`b_u` (chance-adjusted baseline)** = `|resolvable_pool ∩ IG_top3| /
  |resolvable_pool|` — reported *alongside*, never *instead of*, the raw
  alignment rate. A high raw alignment rate could simply reflect that the
  resolvable pool is small enough that IG's top-3 covers much of it by
  chance; `b_u` quantifies that floor so the raw rate can be read against
  it, not taken as self-evidently meaningful.
- **Item titles are read directly from the raw metadata's clean `item_title`
  field**, not from the concatenated title+description text used elsewhere
  for display. This was a real bug fix: the concatenated field produces
  titles up to several thousand characters of marketing copy, and matching
  against that text was shown (by direct inspection of flagged
  false-positive cases) to spuriously "resolve" against common English
  words appearing in product descriptions, not product identifiers.

### 6.3 Results, and the explicit reconciliation with Experiment 4

GPT-4o-mini, `retrieval_only_v2` vs. `attribution_retrieval_v2`, n=100:

| Metric | retrieval_only_v2 | attribution_retrieval_v2 | Status |
|---|---|---|---|
| `reference_coverage` (any claim type) | 77% | 82% | Not significant |
| `causal_traceability_rate` (causal_connection only) | 15% | 20% | Not significant (McNemar p=0.38) — **superseded, see below** |
| `ig_reference_alignment_pooled` (any resolved ref.) | 86.4% | 97.4% | Significant |
| `explicit_attribution_alignment_pooled` (causal_connection only) | 81.3% | 95.2% | CI crosses zero |
| resolver-vs-judge agreement | 90.8% | 97.6% | Descriptive |

**Explicit reconciliation (asked for directly, worth stating plainly)**:
`causal_traceability_rate` was computed with the **original claim-level-
only resolver** — the same one Experiment 4 later proved systematically
undercounts item-level references that are only identifiable from the
*full* explanation text, not the isolated claim sentence (Section 8.2).
Experiment 4's fully-audited re-analysis of this exact same underlying
question (25.0% / 50.0%, McNemar p = 2.2×10⁻⁵, Section 8.4) **supersedes**
this row — it is not a second, conflicting finding, it is a corrected
measurement of the same thing. The other rows above (`reference_coverage`,
the two alignment-conditional-on-resolution metrics) were not directly
targeted by the Experiment 4 fix and have not been re-verified under the
new scheme; they should be read as a probable **lower bound** given they
share the same original resolver limitation, not as independently
confirmed numbers.

---

## 7. Experiment 3 — counterfactual masking

### 7.1 What question this answers, and why it's a distinct test from Experiment 2

Experiment 2 asks whether cited evidence *aligns* with IG. It does not ask
whether IG's attribution is itself *causally real* — IG could in principle
be internally consistent (Experiment 1) and textually aligned with
citations (Experiment 2) while still not corresponding to anything that
actually changes the model's output if removed. Experiment 3 tests this
directly: take the IG-identified items, **remove them from the real input**,
and measure whether the model's score for the target item actually moves.

### 7.2 Interventions: why two, and why neither is treated as ground truth

- **Deletion-and-reconstruction** (primary): remove the item and re-pad
  the sequence. Under this architecture's **left-padding** (real items
  right-aligned against a fixed `seq_len`), this has a specific, documented
  asymmetry: items **more recent** than the deleted one keep their original
  position, while items **older** than it shift one slot later (since the
  sequence is re-padded from the left). This is an unavoidable consequence
  of the padding scheme, not a bug, and is reported explicitly rather than
  assumed away.
- **Masking** (sensitivity): overwrite the item with the pad token in
  place, preserving every other position exactly. This avoids the
  position-shift asymmetry above but introduces a different distortion
  (the model sees a pad token where the attention mechanism expects a
  real item).

Since neither intervention is a perfect operationalization of "remove this
interaction," **agreement between the two is the signal that strengthens a
conclusion** — a result that holds under both is much more trustworthy than
one that only holds under one.

### 7.3 Controls, and why these specific ones

Four conditions, each removing the **top-m** items by a different ranking
rule:

- `magnitude_topm` — IG's production ranking convention (sum of absolute
  attribution).
- `signed_topm` — the signed convention from Experiment 1 (net, not
  absolute, attribution) — included specifically because Experiment 1
  showed magnitude and signed meaningfully disagree.
- `low_attribution_topm` — the **lowest**-ranked items by magnitude (a
  "removing something, but not what IG says matters" control).
- `random_topm` — uniformly random items, repeated and averaged over
  multiple draws, to control for "does removing *anything* move the score,
  regardless of what."

The comparison that matters is **not** "does removing magnitude/signed
items move the score" in isolation (removing *any* items will move the
score somewhat) — it's whether magnitude/signed items move it **more than**
the random and low-attribution controls do.

### 7.4 Metrics, reported per condition per intervention

For each (condition, intervention) pair: **mean signed delta**
(`original_score − intervention_score`, averaged — positive means removal
*reduced* the target score, i.e. the removed item was supporting the
recommendation), **mean absolute delta** (`|delta|`, averaged — magnitude
of influence regardless of direction), and **fraction with positive signed
delta** (how often the removed item was actually supportive, not just
influential in either direction). Between-condition comparisons use the
same paired user-level bootstrap as Section 3.4 (resample users, recompute
condition means, 10,000 resamples, 95% CI on the difference).

### 7.5 Why `topm` is parameterized, and what changed between settings

The production setting is `topm=3`. Requiring a user's real history to be
at least `2×topm` long (so that top-m and the controls don't overlap or
exhaust the history) **excludes 85 of 100 users at topm=3**, leaving only
n=15 — a severe, unavoidable sample collapse at the production setting. A
`topm=1` sensitivity run (minimum history length 2) keeps n=85, and
materially changed the picture:

| | topm=3 (n=15) | topm=1 (n=85) |
|---|---|---|
| `signed` vs `random`, deletion signed Δ | CI barely excludes 0 ([0.004, 1.378]) | CI clearly excludes 0 ([0.211, 0.620]) |
| `signed` vs `random`, masking signed Δ | significant | significant |
| `magnitude` vs `random`, deletion signed Δ | not significant | **not significant** (consistent) |
| `magnitude` vs `random`, deletion abs Δ | significant | significant |

**Interpretation**: at the better-powered `topm=1`, **signed** attribution
reliably beats both controls on *signed* delta (the direction-sensitive
outcome the thesis actually cares about — does the cited evidence support
the recommendation, not just correlate with it). **Magnitude** attribution
beats the controls on *absolute* delta but not *signed* delta at either
sample size — consistent with Experiment 1's finding that magnitude's
top-3 picks are less than half positive on average. The topm=3 vs topm=1
comparison also resolved an earlier apparent deletion-vs-masking
disagreement at topm=3 as small-sample noise, not a real effect — it
disappears once n grows.

---

## 8. Experiment 4 — explanation-level faithfulness (the centerpiece)

### 8.1 What makes this different from Experiments 2 and 3

Experiment 2 checks whether cited evidence aligns with IG. Experiment 3
checks whether IG's top-ranked items causally matter. Neither, on its own,
checks whether **the explanation's own claimed evidence**, traced all the
way through to a **verified position in the real SASRec input sequence**,
actually moves the model's score. Experiment 4 is this direct test, and is
the thesis's most literal operationalization of "faithfulness": does the
reason the explanation gives verifiably drive the behaviour it's
explaining?

### 8.2 The classification-methodology correction (why it mattered enough to redo)

The original approach classified each extracted causal claim using only
its **isolated claim sentence** (e.g., "...recent history with SheaMoisture
products" — brand-level, not a specific product). Direct inspection of one
record found that the *same row's full explanation text* named a specific,
real historical product verbatim ("...the Fruit Fusion Coconut Water
Weightless Creme Rinse...", matching a real history item exactly) — the
claim-level classifier never saw this because it only ever searched the
isolated sentence. Since this is precisely the quantity Experiment 4's
headline result depends on, under-detecting it would **bias the thesis's
central faithfulness claim downward**, not just introduce noise — so it
was treated as a correctness bug requiring a full methodological redo, not
a minor tweak.

The fix introduces a **two-field schema**, both kept, neither replacing the
other:

- **`claim_classification`** — what the isolated claim sentence alone
  identifies (the original, narrower reading — preserved because it's
  still the right unit of analysis for some purposes, e.g. "how
  self-contained is a single generated sentence").
- **`explanation_reference_classification`** — what the **complete**
  explanation text uniquely identifies. This is the field Experiment 4's
  traceability and faithfulness statistics are actually computed from.

An item only counts as `explicit_unique_historical_reference` at the
explanation level when an **exact, multi-word phrase match** (≥3 words,
with a within-user uniqueness check — the phrase must not match any other
item in that same user's history) uniquely identifies one real historical
item, matched against **clean titles** read directly from raw metadata
(not the long title+description text — see Section 6.2's bug). **Brand-name-
only matches never qualify** — the thesis's explicit rule is that
brand-match-alone must not be used to infer a specific product, since
process-of-elimination on "only one item from that brand" is not the same
as the explanation actually naming the product.

Two automated precision flags are attached to every upgrade, surfaced for
human review rather than silently trusted:
- **`target_title_overlap_risk`** — the matched phrase also appears in the
  *target* item's own title, which could mean the explanation is
  re-describing the recommended item rather than naming a historical one
  (checked by hand for all flagged cases in this thesis; all were
  legitimate — e.g. the same product line purchased previously in a
  different size/collection).
- **`hedge_language_present`** — the explanation contains hedging language
  ("no direct evidence...", "isn't a direct link...") elsewhere in the
  text, which may undercut whether the cited product is actually connected
  to the *stated reason* for the recommendation (condition 3 of the
  classification rule — not fully automatable, flagged for human judgment
  rather than assumed either way).

**Calibration history, reported honestly rather than smoothed over**: an
automated version restricted to ≥4-word phrase matches (reasoning that
3-word matches risk being generic categories) was checked against an
independent blind human relabeling of a 121-claim stratified sample and
found to cost 29 false negatives for almost no precision gain — genuine
3-word product identifiers ("aloe vera gel," "thermal shine spray") were
being suppressed by the word-count floor alone. The 3-word tier (with its
existing uniqueness/distinctiveness safeguards) was reinstated on this
evidence. The resulting automated classifier was then checked again
against the same human sample: 91.8% precision, 78.9% recall on the
`explicit_unique` class — good enough to use as a starting point, not good
enough to trust unverified. **The final numbers below come from a
subsequent full independent human audit of all 235 causal claims**
(every record, confirmed, not a sample),
which corrected 35 of the automated classifier's 121 `explicit_unique`
calls down to a weaker class — all 35 corrections were false-positive
removals, none were missed upgrades, giving a final real-world precision
of 71.1% for the automated pass alone, reinforcing why the full audit was
necessary rather than optional.

### 8.3 Question A — traceability (paired, full user universe)

**Definition**: for each `(user, arm)`, traceable = at least one claim's
`explanation_reference_classification == explicit_unique_historical_reference`.
A `(user, arm)` with **zero recorded causal claims at all** is treated as
genuinely untraceable (not missing data) for that arm — if there's no
causal claim, there is nothing to resolve, which is a real zero on this
measure, not an absence of information.

This is tested as a **paired binary comparison over the full 100-user
universe** (not just users where both arms happen to be traceable — using
only that subset would be a selection-biased comparison). Statistical
procedure: the same paired-bootstrap-plus-McNemar machinery from Section
3.4, reused directly.

**Result**:

| | retrieval_only_v2 | attribution_retrieval_v2 |
|---|---|---|
| Traceability rate | 25/100 (25.0%) | 50/100 (50.0%) |

Paired bootstrap 95% CI on the difference: **[+15.0, +36.0] pp**. McNemar
2×2: both=20, neither=45, retrieval_only-only=5, attribution_retrieval-
only=30. Exact McNemar p = **0.0000224**. This is a clean, statistically
decisive result: attribution guidance roughly doubles the rate at which an
explanation identifies a specific, resolvable historical interaction.

### 8.4 Question B — behavioural faithfulness (paired counterfactual)

**Setup**: among the 20 users where *both* arms independently resolve to
an `explicit_unique_historical_reference`, every cited `(user, item)` pair
is first **sequence-validated** — confirmed to actually occur in that
user's real SASRec input sequence (not merely in the exported historical
metadata listing) — before any counterfactual score is computed. All
22 unique `(user, item)` pairs needed (18 users share one item across both
arms, 2 users have two distinct items) passed validation: 22/22.

**The critical structural fact, reported explicitly rather than averaged
away**: for **18 of the 20** matched users, both arms cite the **same**
historical item. Since the model and the user's real sequence are
identical regardless of which arm is being explained, the counterfactual
effect for those 18 is **necessarily identical across arms by
construction** — this was verified directly (byte-identical scores
asserted, not assumed) rather than taken on faith. Only the **2**
different-item users can provide genuine between-arm contrast on
counterfactual effect size. Every statistic below is reported **both**
pooled over all 20 (explicitly caveated) **and** restricted to the 2
different-item users (descriptive only, no CI implied at n=2) — exactly so
the 18 structural non-comparisons can't be mistaken for 20 independent
pieces of evidence.

**Results** (deletion = primary, masking = sensitivity, same as Section 7):

| Intervention | Subset | retrieval_only mean signed Δ | attribution mean signed Δ | Paired diff | 95% CI / note |
|---|---|---|---|---|---|
| Deletion | All 20 pooled | 0.341 | 0.429 | +0.089 | [0.000, 0.264] — boundary artifact of 18 structural zeros, not robust evidence |
| Deletion | 2 different-item only | −0.065 | 0.822 | +0.886 | Descriptive only, n=2 |
| Masking | All 20 pooled | 0.357 | 0.267 | −0.090 | [−0.285, +0.016] — crosses zero |
| Masking | 2 different-item only | −0.103 | −1.002 | −0.899 | Descriptive only, n=2 — **sign reverses vs. deletion** |

**Why the pooled CI is not read as evidence**: with 18 of 20 diffs
mechanically forced to exactly zero, the bootstrap distribution is a huge
point mass at zero with only 2 users able to move it at all — a lower
bound landing at `0.0000` reflects resampling arithmetic (occasionally
drawing neither informative user), not a population-level signal, and is
explicitly documented as such rather than reported as a significant
finding.

**Why the 2-case result is reported but not adjudicated**: under deletion,
attribution_retrieval's cited item shows a clearly stronger, consistently
positive effect than retrieval_only's; under **masking, the same
comparison reverses sign**. This mirrors the deletion/masking disagreement
already seen and resolved as small-sample noise in Experiment 3
(Section 7.5) — but that resolution required growing n from 15 to 85.
Here n=2, with no way to grow it further within this claim universe, so
the disagreement is reported as genuinely unresolved, not adjudicated in
either direction.

### 8.5 Conclusion for Experiment 4

Attribution-guided explanations more frequently identify a specific,
resolvable historical interaction than retrieval-only explanations (25.0%
vs. 50.0%, McNemar p < 0.0001) — a traceability improvement. Among the users where both arms happen to cite an
identifiable interaction, the paired design cannot establish a behavioural
faithfulness difference: 18 of 20 pairs are structurally uninformative for
an arm comparison by construction, and the only 2 informative cases
disagree in sign between the two intervention methods. **Traceability and
behavioural faithfulness are empirically distinct outcomes in this system**
— improving one did not demonstrably improve the other, and the thesis
reports this as a finding in its own right rather than treating the
traceability result as a proxy for faithfulness.

---

## 9. Experiment 5 (human evaluation) — removed from scope

A blinded human-rater comparison (clarity / evidentiary support /
usefulness / trust, paired per case, Likert + forced-choice preference) was
designed but **removed from the thesis's scope**, pending supervisor
confirmation, because IRB/ethics approval had not been initiated and the
experiment was a proposed evaluation method rather than a required one.
Experiments 1–4 already provide a coherent technical answer to the thesis's
core question (numerical reliability, attribution alignment, behavioural
influence, explanation traceability, explanation-level faithfulness)
without requiring a claim about *perceived* quality. Consequently: any
thesis objective that promised improved user trust/usefulness/satisfaction
as an established outcome must be **reframed as a potential benefit, not an
empirically demonstrated one**, and the limitations/future-work section
should state plainly that this thesis does not empirically assess human
perception of the explanations — recommending a properly IRB-approved
human evaluation as future work, rather than silently dropping the topic.

---

## 10. How it all ties together — the thesis's actual contribution

Read end to end, the evaluation supports a specific, bounded claim rather
than a sweeping one:

- The underlying recommender is non-degenerate (Section 1) and the
  attribution mechanism driving the explanations is numerically sound
  (Section 5) — so any later result is attributable to the explanation
  design, not to a broken foundation.
- Semantic grounding is **high and equivalent** between the two arms
  (Section 3) — attribution guidance is not winning by making things up
  less, it's equivalent on that axis.
- IG's attributed items are textually aligned with what explanations cite
  (Section 6, with the Experiment 4 correction applied) and **causally
  real** under direct intervention, at least for the signed convention
  (Section 7) — so the attribution signal being used to guide retrieval is
  not decorative.
- Attribution guidance **substantially and significantly increases** how
  often an explanation names a specific, verifiable historical interaction
  (Section 8.3) — the traceability half of the thesis's objective is met
  with strong evidence.
- Whether that increased traceability translates into **improved
  behavioural faithfulness of the specific explanations generated** remains
  **open** — not because the test failed, but because the paired design,
  applied honestly, turned out to have very little information content
  once the structural overlap between arms is accounted for (Section 8.4).
  This is reported as a genuine limitation and a distinct empirical
  question for future work, not folded into the traceability result.

The methodological throughline across every section above — pre-registered
primary/secondary splits, paired (never independent-samples) resampling,
Holm correction scoped to genuine primary families, complementary rather
than singular interventions, two-field classification schemas that preserve
rather than discard the narrower reading, and explicit "this doesn't
establish X" caveats attached to every result that could be over-read — is
itself part of the thesis's contribution: a framework for evaluating
attribution-guided explanation faithfulness that does not let a positive
result on one axis (traceability) stand in for a positive result on a
different axis (behavioural faithfulness) it was never designed to test.

---

## 11. Implementation: the evidence-count × direction-awareness ablation

This section documents the actual code changes behind the four-condition
ablation referenced in Sections 2–3 (B/C/D plus the topm=3-direction
condition that completes the 2×2). It is a changelog, not a results
section — for the numbers themselves see Section 3.5's extension below and
the consolidated workbook.

### 11.1 Motivation and the four conditions

Two limitations in the original `attribution_retrieval_v2` pipeline (B)
motivated this work:

1. **Evidence-count mismatch**: `retrieval_only_v2` shows the generator its
   last 10 raw historical items; `attribution_retrieval_v2` showed only the
   top-3 IG-selected items. Any comparison between the two arms was
   confounded by this 3×-evidence gap, not just by *which* evidence was
   selected.
2. **Direction blindness**: IG's production selection ranks by attribution
   *magnitude* (`sum(|attribution|)`), with no regard for sign. Experiment
   1 (Section 5) already found 28.7% of magnitude-top-3 picks have a
   net-*negative* signed contribution — yet nothing in the generation
   pipeline told the LLM this; a magnitude-selected item could be, and
   sometimes was, described as supporting evidence when IG's own signed
   attribution said the opposite.

Four conditions test these independently, forming a full 2×2 (not just a
staged B→C→D chain, which would conflate "D's effect over C" with the
combined B→D effect):

| Condition | Code name | Item count | Selection | Direction labels |
|---|---|---|---|---|
| B (baseline, unchanged) | `attribution_retrieval_v2` | 3 | magnitude top-m | No |
| C | `attribution_retrieval_v2_top10` | 10 | magnitude top-m | No |
| "B+direction" | `attribution_retrieval_v2_directional` | 3 | magnitude top-m (same 3 as B) | Yes |
| D | `attribution_retrieval_v2_top10_directional` | 10 | magnitude top-m (same 10 as C) | Yes |

**Non-negotiable design constraint carried through every change below**: B
and C's item *selection* is never altered by adding direction-awareness.
"B+direction" uses the *exact same three positions* B selects; D uses the
*exact same ten positions* C selects. Direction-awareness is purely an
additional label attached to an unchanged selection — otherwise a C-vs-D or
B-vs-"B+direction" comparison would be confounded by a selection change on
top of the direction change, defeating the point of isolating it.

### 11.2 `src/explain/attribution.py` — the signed-attribution primitive

**Added** `integrated_gradients_full(model, seq_ids, target_item, device,
ig_steps)` → `(magnitude, signed)`: a single Captum `IntegratedGradients`
call returning *both* conventions as full per-position arrays (every
position, not top-m-selected). `signed = attributions_np.sum(axis=-1)` (no
`abs()`) — deliberately the *identical* line already used and validated in
`src/eval/ig_attribution_audit.py`'s `compute_ig()` (Experiment 1), not a
second, independently-written implementation that could silently diverge in
convention (e.g. summing signed per-dimension contributions is **not**
mathematically the same as taking the sign of the existing magnitude sum —
this distinction was flagged explicitly before implementation and is why
this function exists at all rather than just `sign(magnitude)`).

**Added** `classify_signed_direction(value, non_pad_signed, near_zero_factor=0.1)`
→ `"supports"` / `"opposes"` / `"unclear"`: reuses Experiment 1's exact
relative-threshold convention (`eps = 0.1 × mean(|signed|)` over the user's
own non-padding positions) rather than an absolute cutoff — so "near zero"
means the same thing here as it already means in the frozen Experiment 1
audit, not a newly-invented threshold.

**Refactored** `integrated_gradients_attribution()` (B/C's existing
magnitude-selection function) to call `integrated_gradients_full()`
internally and derive its top-m positions from the returned `magnitude`
array. **Signature and return values are byte-for-byte unchanged** — every
existing caller (`generate_explanations.py`'s B/C selection,
`src/eval/robustness_check.py`) required no changes and was verified
(by tracing the arithmetic, not just by inspection) to receive identical
output to before the refactor. This was done specifically so there is
exactly one code path computing IG magnitude in the production pipeline,
not two that could drift apart.

### 11.3 `src/explain/prompts.py` — the direction-aware prompt template

**Added** `_grounding_instructions_v2_directional()`: the same 11 rules as
the existing `_grounding_instructions_v2(guided=True)`, plus a new **rule
12** instructing the generator that each USER EVIDENCE item carries a
SUPPORTS/OPPOSES/UNCLEAR label, that OPPOSES items must not be described as
favorable, and that UNCLEAR items must not be described as clearly
supporting or opposing. This rule is the entire mechanism by which direction
information is "communicated" — everything else about the prompt shape is
unchanged.

**Added** `build_grounded_prompt_v2_directional(user_id, target_item_id,
target_item_text, user_evidence_items, target_evidence_docs,
extra_instruction)`: same structure as `build_grounded_prompt_v2`, except
`user_evidence_items` is a list of `(text, direction)` tuples rendered as
`- [SUPPORTS] <text>"` / `- [OPPOSES] <text>` / `- [UNCLEAR] <text>` instead
of plain text lines. This function is deliberately **count-agnostic** — it
renders whatever list it's given, which is why both "B+direction" (3 items)
and D (10 items) reuse the identical function and the identical
`build_prompt("attribution_retrieval_v2_top10_directional", ...)` dispatch
string; the "top10" in that internal dispatch key is a historical artifact
of which condition was built first, not a constraint on item count.

**Wired into** `build_prompt()`'s dispatcher as a new branch, dispatched
before the existing `("attribution_retrieval_v2", "retrieval_only_v2")`
tuple check so it doesn't interfere with B's dispatch.

### 11.4 `src/generate_explanations.py` — orchestration

This is where most of the actual engineering happened, additively:

- **C's selection**: a second call to `integrated_gradients_attribution()`
  (unchanged function, Section 11.2) at `topm=exp_cfg["top_m_influential_top10"]`
  (a new, separate config key — B's `top_m_influential` is never read for
  this), gated behind `if "attribution_retrieval_v2_top10" in variants or
  "attribution_retrieval_v2_top10_directional" in variants:` so a config
  requesting only D still computes the selection D depends on.
- **D's direction labels**: one additional `integrated_gradients_full()`
  call, gated behind `if "attribution_retrieval_v2_top10_directional" in
  variants:`, with signed values looked up at the *already-computed*
  `top_positions_10` (never re-derived) — guaranteeing D's items are
  identical to C's by construction, not merely by coincidence of
  deterministic computation.
- **"B+direction"'s direction labels**: the same pattern, but looked up at
  the original `top_positions` (B's selection, computed unconditionally for
  every user regardless of which variants are requested), gated behind
  `if "attribution_retrieval_v2_directional" in variants:`.
- **Four new per-variant dispatch branches** (generation + retry, one pair
  per new condition), each calling the appropriate prompt builder with the
  appropriate evidence list — no new retrieval logic; all four conditions
  reuse `EvidenceRetriever.retrieve()` unchanged, varying only the
  `history_query` text fed into it (built from whichever item set applies)
  and which prompt builder renders the result.
- **Per-variant evidence bookkeeping**: `guidance_texts_by_variant`,
  `guidance_item_ids_by_variant`, `other_texts_by_variant` dicts map each
  variant name to its correct evidence/citation-scoring inputs. **This
  surfaced and fixed a real pre-existing bug**: the citation-overlap and
  personalization-support scoring lines were hardcoded to always use the
  topm=3 `influential_texts`, regardless of variant — harmless while
  `attribution_retrieval_v2` was the only IG-guided variant in existence,
  but would have silently scored every new condition's citation precision
  and personalization support against the *wrong* (3-item) evidence set.
  Generalized to a per-variant lookup with the original hardcoded behavior
  preserved exactly as the fallback default for every pre-existing variant.
- **New output fields** on every saved explanation record:
  `n_valid_historical_items`, `historical_evidence_word_count`,
  `prompt_word_count` (word counts as a token-count *proxy* — no tokenizer
  dependency was added), and, for the two direction-aware conditions only,
  `historical_item_signed_scores` / `historical_item_directions` (empty
  list for every other variant) — saved so a later "does the explanation's
  stated direction agree with its signed IG attribution" audit can be
  computed without rerunning the model.

### 11.5 Evaluation-pipeline wiring (no new evaluation logic)

- **`src/eval/semantic/run_claim_evaluation.py`**: four new entries added to
  the hardcoded `RESULT_PATHS` dict (one per new condition), each mapping a
  `(model, variant, version)` key to its `explanations_*.json` path. The
  script's existing resume-by-skip logic (keyed on `model/variant/version/
  user_id`, reading the existing output file first) meant each new
  condition's claims could be appended to the *same* frozen
  `claims_rule7.jsonl` without re-processing or re-billing the already-judged
  8,211+ claims from every pre-existing arm — verified by checking the
  primary comparison's numbers reproduced exactly, unchanged, after each
  incremental run.
- **`src/eval/semantic/paired_statistical_comparison.py`**: seven new
  comparison specs added to `SECONDARY_EVIDENCE_COUNT_ABLATION` (B-vs-C,
  retrieval_only-vs-C, C-vs-D, retrieval_only-vs-D, B-vs-"B+direction",
  "B+direction"-vs-D, retrieval_only-vs-"B+direction") — all exploratory,
  none added to the Holm-corrected primary family, per the same discipline
  as every other secondary comparison in this file. No change to the
  bootstrap/Holm/McNemar machinery itself (Section 3.4) — these are new
  *inputs* to existing, unmodified code.

### 11.6 New config files

Four new YAML configs (`configs/beauty_dev_openai_v2_top10.yaml`,
`..._top10_directional.yaml`, `..._directional.yaml`), each a near-copy of
the config that actually produced B's results
(`beauty_dev_openai_v2.yaml` — same checkpoint, dataset, retriever,
generator, `num_eval_users=100` with the identical `random.Random(42)` draw
so every condition runs over the *same* 100 users as B, which the paired
comparisons and any later Experiment-4-style matching require), each
listing only its own new variant in `variants:` and writing to its own
`results_dir` — B's and C's own files are never touched or rerun by a later
condition's config.

### 11.7 What this did and didn't require

No changes to: SASRec, the trained checkpoint, the FAISS retriever's
scoring formula, the quality gate, the claim-extraction or judge prompts,
the bootstrap/Holm statistical machinery, or any already-frozen result
file. Every change was additive (new functions, new dict entries, new
config files) with one exception — the `integrated_gradients_attribution()`
refactor in 11.2 — which was verified behavior-preserving before being
treated as safe. The one real bug found in the process (11.4's citation/
personalization scoping) was a latent issue in the *existing* code, not
something introduced by this ablation; it would have silently produced
wrong per-record diagnostics for any future variant added the same way,
with or without this specific project.

### 11.8 Directional faithfulness of generated explanations

A blind directional audit was conducted to assess whether generated
explanations accurately communicated the signed attribution directions of
historical interactions, for the two direction-aware conditions
("B+direction" and D). The analysis distinguished between references to
historical items and explicit statements about their contributions to the
recommendation. Statements inferring user preferences from historical
interactions were not considered explicit attribution claims — this
distinction was added after a first annotation pass scored a canonical
example ("...your previous interaction with the KLAIYI hair bundles
suggests an interest in products related to hair styling...") as
correctly communicating positive attribution, when the sentence makes no
claim about the item's contribution to the recommendation at all, only an
inference about the user. The audit tooling (`build_directional_audit_sample.py`,
`score_directional_audit.py`) enforces this via two separately-scored
fields — `item_reference` (mentioned/not_mentioned/ambiguous) and
`expressed_direction` (supports/opposes/unclear/not_stated/ambiguous,
meaningful only when mentioned) — rather than one combined judgment, so
"referenced but silent on direction" and "referenced and wrong about
direction" are never collapsed into the same outcome.

Among the 274 mentioned historical interactions (out of 518 total
explanation/item pairs sampled, stratified to include every explanation
containing at least one OPPOSES- or UNCLEAR-labeled item plus a random
comparison sample of SUPPORTS-only explanations), a pronounced asymmetry
was observed:

| True signed direction | n (mentioned) | Omitted | Correctly stated | Reversed |
|---|---|---|---|---|
| supports | 163 | 158 (96.9%) | **0 (0%)** | 5 (3.1%) |
| opposes | 97 | 40 (41.2%) | 57 (58.8%) | 0 (0%) |
| unclear | 14 | 13 (92.9%) | — | 1 (7.1%) |

Of 163 interactions with positive signed attribution, **none** were
correctly described as supporting the recommendation — direction was
omitted for 158 (96.9%), and 5 (3.1%) were described in the opposite
direction. Among the 97 interactions with negative signed attribution, 57
(58.8%) were correctly described as opposing the recommendation, 40
(41.2%) had no explicit directional statement, and no reversals occurred
in this group.

At the explanation level — pooling the two direction-aware conditions
(n = 166 explanations; 86 from D, 80 from "B+direction"), with 95% CIs from
a bootstrap resampling *explanations*, not items (the 518 item rows are
not independent observations; they cluster within 166 explanations, so an
item-level CI would overstate precision) — 86.1% of explanations contained
at least one directional omission (95% CI: 80.7–91.0%), directional
reversals occurred in 3.0% (95% CI: 0.6–6.0%), and 25.9% contained at
least one exact directional match (95% CI: 19.9–32.5%). The two conditions
show the same pattern individually (omission 87.2% for D vs. 85.0% for
"B+direction"; reversal 3.5% vs. 2.5%), so this is not specific to one
evidence count.

These findings indicate that the primary limitation is the omission of
explicit directional information, not frequent misrepresentation of
attribution sign. The generator is substantially more successful at
communicating negative contributions than positive ones. A plausible
mechanism: positively-attributed interactions are consistently expressed
through general statements about inferred user interest ("suggests a
preference for...", "indicates a positive inclination towards...") rather
than explicit claims about their contribution to the recommendation,
whereas negative attribution is comparatively often stated outright
("shown some opposition to...").

**This is an association, not a demonstrated causal mechanism.** The
semantic-grounding results (Section 11's ablation: `UPR_pooled` rising
under direction-aware prompting, most clearly at the 3-item count) and
this directional-omission finding are consistent with the hypothesis that
the generator's fallback inference language for positively-attributed
items is what the semantic judge is flagging as unsupported — but that
link has not been established at the explanation level, only observed as
two separately-measured patterns that point the same way. Confirming it
requires directly joining the directional audit's outcomes to the
semantic judge's per-claim verdicts for the same explanations, which has
not yet been done.

**Annotation safeguards checked before treating this as final**: zero
structural inconsistencies between the two fields across all 518 rows
(every `mentioned` row has a non-blank `expressed_direction`, every
`not_mentioned`/`ambiguous` row has a blank one); exact per-condition
denominators (154 mentioned items / 86 explanations for D, 120/80 for
"B+direction") sum correctly to the pooled totals; a face-validity spot
check of both the `not_stated`/true-supports bucket and the
`opposes`/true-opposes bucket confirmed the annotated text matches the
assigned category in every sampled case. The 0/163 result is strong
evidence of a failure to explicitly communicate positive attribution
*within this sample*, under *this* prompt wording — it is not evidence
that the underlying model is incapable of doing so, and should not be
read as a general claim beyond what was tested.

**What Experiment 4 should establish next**, keeping three questions
explicitly separate rather than letting a result on one stand in for the
others: (1) does the explanation preserve the direction of the model's
attribution (this section); (2) can its claims be traced to the supplied
historical interactions and retrieved evidence (Experiment 4's
traceability analysis, still pending for these four conditions); (3) does
communicating signed attribution improve explanation faithfulness and
groundedness relative to the non-directional baseline (requires
explicitly joining (1) and (2) to the grounding results, not yet done).
Chapter 4 should be written once all three are in, not revised piecemeal
as each one lands.
