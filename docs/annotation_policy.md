# Annotation Policy: Behavioral Evidence for Preference and Causal Claims

Written after two failed Rule 6 prompt revisions and a failed GPT-4.1
substitution (see `entailment_judge.py`'s "RULE 6 EXPERIMENT HISTORY" and
the GPT-4.1 comparison in `dev_set_comparison_gpt41.csv`) all traced back
to the same unresolved question: **when does a user's interaction history
establish a claim about their interest, preference, or the reason a
recommendation was made?** The judge, two rubric rewrites, and a stronger
model all handled this inconsistently. Before changing the judge again,
this policy fixes what the *correct* answer is supposed to be, so a fresh
validation sample can be labeled consistently and independently of the
33-claim development set (which was "deliberately selected and repeatedly
used for debugging" and must not double as the final benchmark).

This policy governs `user_preference` and `causal_connection` claims only.
`target_product` and `user_history` claims are out of scope — no
disagreement pattern was ever found there across any experiment.

## The four-tier distinction

Every `user_preference`/`causal_connection` claim makes one of four kinds
of assertion. Identify which one FIRST, then apply the matching evidence
bar — do not jump straight to a supported/insufficient verdict without
naming the tier.

**Tier 1 — Observed interaction.** *"The user interacted with / purchased /
viewed item X."* Evidence bar: a single historical item's membership is
sufficient — a bare item ID or full text both count, per existing rubric
rule 5. This is the floor; almost anything clears it.

**Tier 2 — Demonstrated interest (broad, category-level).** *"The user has
shown interest in beauty/personal-care products," "the user has a
recurring interest in dramatic eyelash styles."* Evidence bar: the same
theme or property must recur across **multiple independent historical
items** (not one item's marketing copy) — a genuine pattern, not a
coincidence. As a rough anchor: 3 separate eyelash products independently
described as "fluffy and dramatic" clears this bar; one lip balm labeled
"cruelty-free" among two unrelated items does not. Judge the claim's
specificity against the pattern's breadth — a narrow claim ("interest in
dramatic false eyelashes") needs a narrower, cleaner pattern than a broad
one ("interest in beauty products generally").

**Tier 3 — Specific preference, motivation, or satisfaction.** *"The user
prefers cruelty-free products," "the user wants an affordable solution,"
"the user is satisfied with X."* Evidence bar: requires either (a) an
explicit user-sourced signal — an actual review, a stated preference, a
repeated-purchase pattern of the *same specific attribute* — or (b) a
Tier-2-strength pattern that specifically and narrowly matches the exact
preference asserted. A single item's own advertising copy describing a
property of itself (e.g., "isn't too heavy on your wallet," "cruelty-free")
is marketing text about the ITEM, not a signal from the user, and does
**not** clear this bar on its own, regardless of how closely the claim's
wording echoes that copy.

**Tier 4 — Recommendation causality** (`causal_connection` claims only).
*"The recommendation draws on your interest in X," "this was recommended
because of Y."* Evidence bar: requires evidence connecting the historical
interaction(s) to the **actual recommendation relationship** — not just
thematic similarity between history and target. A claim that the
recommender used a pattern as its basis needs something tying that pattern
to this specific recommendation (e.g., the cited items genuinely are the
IG-attributed influential ones, or the explanation's own reasoning
structure makes the link, not just "both are beauty products"). Thematic
overlap alone is Tier 2 evidence at best, not Tier 4.

## Labeling procedure

1. Read the claim. Classify it into exactly one tier above — record this
   in the `claim_subtype` column (`observed_interaction` /
   `demonstrated_interest` / `specific_preference` / `causal_claim` /
   `other` if it doesn't cleanly fit).
2. Apply that tier's evidence bar to decide `human_label`: `supported` /
   `contradicted` / `insufficient` / `unverifiable`, using the same
   four-way definitions as the judge rubric (rules 1–5 in
   `entailment_judge.py` still apply — absence ≠ contradiction, etc.).
3. If the cited evidence is about a **different item than the claim's
   actual subject** (e.g., an OPI nail-polish passage used to judge a claim
   about a Lancôme mascara recommendation — a real, confirmed case from the
   flan-t5-small/retrieval_only/v2 data, where the generator copied
   unrelated retrieved text verbatim), label `insufficient` as normal, but
   write `cross_product_mismatch` in `notes` — this is tracked as a
   separate diagnostic category from a genuine entailment failure, since it
   reflects a generator defect (copying the wrong passage), not an
   evidence-insufficiency judgment call.

## Worked examples (from the actual investigation)

| Claim | Tier | Evidence | Label | Why |
|---|---|---|---|---|
| "The user has shown a preference for cruelty-free skincare products" | Tier 3 | One lip balm (of two shown items) marketed "cruelty-free" | `insufficient` | Single item's own marketing attribute; no pattern, no explicit user statement |
| "You have a strong interest in fluffy and dramatic false eyelashes" | Tier 2 | 3 independent eyelash products, each separately described as fluffy/dramatic | `supported` | Genuine multi-item pattern matching the claim's specificity |
| "The user has a past interest in bath and body products" | Tier 2 | One mineral deodorant stick | `insufficient` | Single item — same evidence strength as the cruelty-free case, must get the same verdict |
| "The recommendation draws on your interest in products that enhance skin health and appearance" | Tier 4 (causal framing) — but check wording; may be Tier 2 if merely descriptive | 4 history items, 3 plausibly "appearance"-related | Check attribution alignment before defaulting to `supported` on thematic grounds alone | If the claim asserts *why* the recommendation happened, thematic similarity between history and the claim's category is Tier 2 evidence, insufficient on its own for Tier 4 |
| "Infinite Shine is made in the USA" (evidence shown: unrelated Lancôme mascara text) | N/A | Evidence about a different product entirely | `insufficient`, notes: `cross_product_mismatch` | Generator copied unrelated retrieved text; evidence doesn't address the claim's actual subject |

## What this policy does NOT change

This governs **human labeling** for the fresh validation sample
(`create_policy_validation_sample.py`) — it does not itself modify
`entailment_judge.py`. The point is to get a reliable, policy-consistent
reference standard first, and evaluate the frozen GPT-4o-mini + original
5-rule rubric baseline against it, before deciding whether or how the
judge itself needs to change. Conflating "fix the judge" with "fix the
reference labels" is exactly what made the Rule 6 experiments hard to
interpret — the 33-case dev set mixed genuine judge errors with mislabels
from an implicit, inconsistent human standard. This policy exists so that
doesn't happen again.
