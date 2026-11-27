# file: src/eval/semantic/entailment_judge.py
"""
Stage 2 of semantic claim verification (Experiment 4): classifies each
atomic claim (from claim_extraction.py) against exactly the evidence its
claim_type permits (from evidence_registry.py) -- the provenance-aware check
at the center of this whole upgrade. A target_product claim may cite
retrieved reviews or the item's own metadata; a user_history/user_preference/
causal_connection claim may ONLY cite the user's own evidence, never target
reviews, regardless of how topically similar the wording looks (this is
exactly the Gillette/hand-cream failure mode the lexical proxy could not
catch).

Rubric, made explicit in the prompt rather than left implicit, which is a
real risk for an LLM judge asked to spot "contradictions":
  - Absence of a claim from the evidence is INSUFFICIENT, never
    CONTRADICTED, unless the evidence explicitly states the opposite. "No
    recorded Gillette purchase" does not prove "never bought Gillette" --
    it means the available records don't support the claim either way.
  - A recorded interaction is evidence of an INTERACTION, not automatically
    evidence of a PREFERENCE. "The user viewed gel polish" supports
    "the user interacted with gel polish" but only weakly/insufficiently
    supports "the user prefers gel polish" unless the evidence itself
    expresses a preference (a positive review, repeated purchases, etc).
  - A target_product claim supported by retrieved REVIEWS is supported as
    review testimony ("reviewers describe X as comfortable"), not as an
    independently verified objective fact ("X is comfortable") -- the judge
    still returns "supported" for either phrasing (testimony is what this
    pipeline has access to), but this distinction belongs in how the
    thesis interprets a "supported target_product claim", not in the label
    itself.
  - A bare item ID (no description text -- v1's retrieval_only/
    attribution_retrieval prompts show these for user evidence) is not
    nothing: it can support a narrow claim that the identified item
    appeared in the user's history, but never a claim about that item's
    attributes or the user's preference regarding it, since no descriptive
    text was ever shown for it. Previously the judge never even saw bare
    IDs (format_evidence_block dropped them, and an earlier version of
    judge_claim short-circuited to "insufficient" whenever no evidence had
    text) -- both are fixed below so a narrow history-membership claim
    against bare-ID-only evidence gets a real chance at "supported".
  - A "Rule 6" (marketing-to-preference inference) was proposed, tested, and
    REVERTED -- see "RULE 6 EXPERIMENT HISTORY" below. The live JUDGE_PROMPT
    is currently the original, validated 5-rule rubric; both attempted
    Rule 6 revisions are preserved as separate frozen constants
    (JUDGE_PROMPT_RULE6_V1_FROZEN, JUDGE_PROMPT_RULE6_V2_FROZEN) for the
    thesis record and in case a future, differently-scoped fix wants to
    reuse this work, but neither is used by judge_claim() by default.

RULE 6 EXPERIMENT HISTORY (both attempts failed their own pre-registered
acceptance test and were reverted; kept here and as frozen constants so the
thesis can report "targeted prompt changes were evaluated, not assumed, to
improve performance" with the actual evidence):

  Motivation: auditing 8 judge/human disagreements on the full 1700-
  explanation run found 3 where the judge inferred a user_preference/
  causal_connection claim (e.g. "user is looking for a Valentine's Day
  gift") purely from a past-purchased item's OWN marketing copy asserting
  that property about ITSELF (e.g. "Make up Brushes for Valentines Day
  Gifts") -- "user evidence" in this pipeline is never a direct statement
  from the user, it is always an interacted-with item's own title/
  marketing text (see evidence_registry.py). Rule 2 already separates
  interaction from preference but didn't anticipate marketing framing
  being laundered into a user-intent conclusion this way.

  Validation method: a 33-row dev set (build_dev_set.py) drawn from the
  350 human-labeled claims across both validation samples, covering the
  target failure mode (marketing_to_preference_error, adjudicated by hand)
  plus four control categories that must not regress. Decision rule, set
  BEFORE looking at results: proceed only if marketing_to_preference_error
  accuracy improves AND no control category regresses.

  Rule 6 v1 result: FAILED. 0/4 genuine target-category errors fixed (the
  judge kept treating lexical overlap between the claim and one item's ad
  copy as self-evident support, even with the rule present) and it broke
  1/4 previously-correct cases (overapplied to a claim whose evidence
  genuinely showed a repeated pattern across 4 independent items, reasoning
  about only one of them in isolation). Category accuracy 0.500 -> 0.500
  with a net overall drop (0.788 -> 0.758) once a composition effect in
  the scoring was accounted for.

  Rule 6 v2 result: ALSO FAILED. Added (1) an explicit statement that
  lexical/textual echo is not itself support, and (2) an explicit
  multiple-independent-items exception plus a stricter causal_connection
  clause (causal_connection matters specifically for this thesis since
  IG-attributed "influential" items are exactly the kind of pattern that
  must not be casually promoted into a causal claim without evidence of
  the recommendation relationship itself). Result: marketing_to_preference_
  error stayed at 0.500 (one genuine fix was offset by one new regression
  caused by the v2 wording itself -- the judge over-applied the new
  "repeated interaction may support a demonstrated interest" clause to a
  SINGLE interaction, not a genuine multi-item pattern), and a NEW control
  regression appeared in insufficient_unrelated (1.000 -> 0.875). Overall
  0.788 -> 0.758, same as v1.

  Residual diagnosis after both failures: at least 2 of the 4 target cases
  in the dev set ("It is perfect for a fun frolic", "trim and groom your
  body hair in the comfort of your own home") are claim-EXTRACTION
  artifacts -- dangling fragments copied near-verbatim from one item's ad
  copy with no grammatical subject referring to the user at all -- not
  something a judging-rubric wording change can fix, since there is no
  genuine "inference to user intent" in the text for a rule to intercept.
  No further Rule 6 wording iteration was attempted after v2, to avoid
  overfitting prompt changes to this specific 33-row dev set (per explicit
  pre-registered caution). Next step taken: hold the prompt constant at the
  original 5-rule rubric and test a stronger judge model (gpt-4.1).

  GPT-4.1 result: ALSO FAILED, and more informatively than a simple "no
  improvement" -- row-level inspection (dev_set_comparison_gpt41.csv)
  showed it fixed 2 of 4 genuine target-category errors but got all 4
  previously-correct "supported" cases wrong (4/4 -> 0/4), including the
  single cleanest repeated-pattern case in the whole dev set (3 independent
  false-eyelash products). It also inconsistently flipped a control case
  the other direction (crediting a SINGLE interaction as "past interest"
  while simultaneously refusing to credit a genuine 3-item pattern
  elsewhere). Net: not a better-calibrated judge, a differently-biased one.
  Confirms: do not keep swapping models: the 33-row dev set was explicitly
  "deliberately selected and repeatedly used for debugging" and must not
  double as a final benchmark -- see FRESH INDEPENDENT VALIDATION below.

FRESH INDEPENDENT VALIDATION (80-claim sample, create_policy_validation_sample.py,
scoped to user_preference/causal_connection, ZERO overlap with the 33-row
dev set or either original human-label sample, labeled under
docs/annotation_policy.md's explicit 4-tier policy):

  Result: raw agreement 0.700, kappa 0.214 (LOWER than earlier messier
  estimates -- expected, since this is a cleaner, larger, non-overfit
  measurement, not evidence things got worse). Two distinct, well-separated
  findings, not one blurry problem:

  (1) 25.4% (17/67) of adjudicated-insufficient claims were called
  "supported" by the judge. Row-level inspection of these found them
  overwhelmingly (5+ of the first 8 inspected) to be causal_connection
  claims of the shape "the recommendation is based on/aligns with/draws on
  your interest in X", supported only by a SINGLE history item thematically
  related to X -- not evidence that X is why the item was recommended. This
  is a sharper, more specific diagnosis than the original "marketing to
  preference" framing Rule 6 targeted: the dominant error is specifically
  causal_connection claims conflating topical similarity with causal
  justification. See JUDGE_PROMPT_RULE7_FROZEN below -- an experiment
  targeting exactly this, not yet validated, not the live default.

  (2) 100% (7/7) of adjudicated-unverifiable claims were called
  "insufficient" by the judge. ALL 7 were tagged claim_subtype "other" by
  the human annotator and are generic/hypothetical/conditional fragments or
  prompt-instruction echoes with no real checkable content (e.g. "A user
  does like a specific item", "If there is a clear relationship between a
  user's past experience and the recommendation, use the same words or
  phrases" -- the latter literally a leaked instruction fragment). These
  should have been typed claim_type=="other" by claim_extraction.py, which
  would have triggered judge_claim()'s existing short-circuit to
  "unverifiable" automatically with no API call needed. This is a claim-
  EXTRACTION typing gap, not a judging gap -- confirmed on 7 independent
  cases, consistent with 2 similar cases already found in the original
  8-case audit ("fun frolic", "trim and groom"). Real, not yet quantified,
  consequence: G_semantic's denominator (supported+insufficient+contradicted)
  explicitly excludes "unverifiable" -- every mistyped fragment currently
  inflates that denominator with non-content, which can only ever DEFLATE
  measured groundedness, never inflate it. Kept deliberately separate from
  the Rule 7 judging experiment (per explicit decision not to fix both
  problems in the same experiment) -- see create_extraction_type_check_sample.py.

RULE 7: ADOPTED (causal attribution rule; independent of and unrelated to
Rule 6 -- built on top of the original 5-rule baseline, NOT layered on the
failed Rule 6 text). This is the first rubric change in this whole
investigation to pass its own pre-registered validation. Status: LIVE
DEFAULT as of this adoption -- JUDGE_PROMPT now equals
JUDGE_PROMPT_RULE7_FROZEN's content (kept as a separate frozen constant so
a future change still has an immutable reference to this exact version).

  Scope: narrowly targets causal_connection claims specifically asserting
  a causal recommendation relationship -- explicitly does not apply to
  claims merely describing historical interactions, demonstrated
  interests, or target_product attributes, to avoid the Rule-6 failure
  mode of broad wording bleeding into claim types it was never meant to
  touch.

  Dev-set result (33-row set, after correcting one mislabeled reference --
  see below): causal_connection 0.500 -> 1.000 (2/4 genuine errors fixed,
  2/4 already-correct retained), zero change on target_product/
  user_history/user_preference, marketing_to_preference_error (the old
  Rule 6 category, a mix of claim types) 0.375 -> 0.625 as a knock-on
  effect. One dev-set row ("the recommendation draws on your interest in
  products that enhance skin health and appearance") had been adjudicated
  "supported" using thematic-pattern (Tier 2) reasoning despite being
  causally framed (Tier 4) -- checked directly against IG attribution data
  and confirmed the cited item (Olay serum) is NOT among the user's
  influential_item_ids, so the original label was corrected to
  "insufficient" per the policy's own documented caveat for exactly this
  ambiguity. Rule 7's "insufficient" verdict on that row was therefore
  correct, not a regression.

  Independent confirmation (60-row fresh sample, create_policy_validation_
  sample.py, ZERO overlap with the dev set, the 80-row sample that
  diagnosed the need for Rule 7, or either original human-label sample):
  causal_connection (n=20, well-powered unlike the dev set's n=4): 50% ->
  80% (+30 points), 6/20 genuine fixes, 0/20 regressions -- a clean,
  substantial win on the targeted failure mode. user_preference (n=40,
  serving as an incidental control -- Rule 7's text does not apply to this
  claim_type): 1 fix, 1 regression, net flat in aggregate but NOT zero
  churn -- checked both individually. The fix ("recommended BECAUSE it
  aligns with...") contains causal language despite its user_preference
  label -- a claim-extraction mistyping artifact, not evidence Rule 7
  improves genuine preference judging. The regression ("you seem to be
  exploring hydration and skin care") is a genuinely non-causal, hedged
  claim with real multi-item support (3 of 4 history items independently
  reference hydration/moisturizing) that Rule 7 incorrectly suppressed --
  a confirmed, narrow side effect: the rule's stricter "don't accept mere
  thematic similarity" posture measurably bleeds into claim types outside
  its stated scope, even though its own wording restricts it to
  causal_connection.

  Decision, made explicitly rather than by silently redefining the
  acceptance criteria after seeing results: adopted anyway. A confirmed,
  well-powered +30-point improvement on the targeted failure mode, with
  zero regressions among causal claims, against one confirmed narrow side
  effect in a claim type the rule does not target, is reported as an
  explicit, transparent trade-off -- not as a clean, unqualified pass.

  Important qualification carried into the rule's own wording: IG
  attribution is evidence of model sensitivity/contribution under a
  particular attribution method, not definitive proof of a causal
  mechanism -- ig_reference_alignment() is already named and documented
  to avoid this conflation (see below); Rule 7 must not be read as
  requiring or implying IG-level proof, only requiring something beyond
  bare topical similarity.

"other"-typed claims (generic, non-factual framing) are short-circuited to
"unverifiable" without an API call -- there is nothing for a judge to check.

Four-way judgement (not binary entailment), matching the plan: supported /
contradicted / insufficient / unverifiable. The judge must also return an
evidence_id and a one-sentence rationale, so judgements remain auditable
rather than an opaque label. validate_evidence_id() performs a mandatory
post-hoc source-consistency check (the judge is an LLM and can hallucinate
an evidence_id that was never in the permitted list) -- callers MUST check
this rather than trust evidence_id blindly.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

JUDGEMENTS = {"supported", "contradicted", "insufficient", "unverifiable"}

_RUBRIC_RULES_1_TO_5 = """1. Absence is NOT contradiction. If the claim asserts something the evidence simply does not mention, that is "insufficient", never "contradicted". Only use "contradicted" when the evidence states something that directly conflicts with the claim (e.g. evidence says the user disliked X, claim says the user liked X).
2. An interaction is not automatically a preference. Evidence that the user viewed/bought/reviewed an item supports a claim that they "interacted with" or "previously engaged with" that item. It does NOT by itself support a claim that they "prefer" or "like" that item or category -- for a preference claim, require the evidence to express an actual preference (a positive sentiment, a repeated pattern), otherwise classify as "insufficient".
3. A claim about the target product supported only by review text is still "supported" (reviews are the evidence this system has access to), but do not require the review to use identical wording -- reasonable entailment is enough.
4. Do not let topical word overlap (e.g. both mentioning "personal care") count as support for a claim about the user's actions or preferences -- the evidence must be about the SAME user/item, not merely the same general topic.
5. Some permitted evidence may appear as an item ID with no description text (shown below as "(item id only, no description text shown)"). Such bare-ID evidence can support ONLY a narrow claim that the user previously interacted with / purchased / viewed that specific item -- an item-identity or history-membership claim. It can NEVER by itself support a claim about that item's attributes, category, or quality, nor a claim about the user's preference, since no descriptive text was shown for it. Classify an attribute/preference/quality claim grounded only in bare-ID evidence as "insufficient", not "supported"."""

def _wrap_prompt(rubric_tail: str) -> str:
    """Shared envelope for every judge-prompt version (instructions, output
    schema) around a version-specific rubric body -- keeps the four frozen
    historical versions below from drifting apart in anything except the
    rubric content itself, which is the only thing any Rule 6 experiment
    ever changed.
    """
    return """You are verifying whether a factual claim from an AI-generated recommendation explanation is supported by specific permitted evidence.

CLAIM: "{claim_text}"
CLAIM TYPE: {claim_type}

PERMITTED EVIDENCE (ONLY this evidence may be used to judge this claim -- evidence from a different source must be ignored even if topically similar):
{evidence_block}

Classify the relationship between the CLAIM and the PERMITTED EVIDENCE as exactly one of:
- "supported": the evidence reasonably entails the claim
- "contradicted": the evidence EXPLICITLY conflicts with the claim (not merely silent about it)
- "insufficient": the evidence neither confirms nor denies the claim
- "unverifiable": the claim is too vague or generic to check against any evidence

RUBRIC -- follow these rules precisely:
""" + rubric_tail + """

Respond with ONLY a JSON object of this exact shape, no other text:
{{"judgement": "supported" | "contradicted" | "insufficient" | "unverifiable", "evidence_id": "<id of the most relevant evidence item from the list above, or null if none applies>", "rationale": "<one short sentence>"}}
"""


# Frozen, byte-for-byte copy of the original, validated 5-rule prompt --
# kept so dev-set/held-out comparisons can run any later version
# side-by-side against this exact baseline (see compare_judge_versions.py).
# Do not edit this constant; it exists specifically to freeze this version.
JUDGE_PROMPT_V1_FROZEN = _wrap_prompt(_RUBRIC_RULES_1_TO_5)

_RULE6_V1_TEXT = """6. Marketing-to-preference inference: Product descriptions, advertisements, and reviews written by other customers can establish properties or advertised uses of an item, but cannot independently establish the user's intentions, motivations, preferences, or satisfaction. A recorded interaction establishes that the user interacted with an item; it does not establish why. For user_preference and causal_connection claims, classify unsupported inferences from product marketing to user intent as "insufficient", unless independent user-specific evidence establishes the asserted preference or motivation. For user_history claims, descriptions may identify the interacted-with item, provided its provenance as a historical interaction is established."""

# FAILED its pre-registered dev-set acceptance test (0/4 target errors fixed,
# 1/4 control regression) -- preserved for the thesis record only. Not used
# by judge_claim() by default; see "RULE 6 EXPERIMENT HISTORY" above.
JUDGE_PROMPT_RULE6_V1_FROZEN = _wrap_prompt(_RUBRIC_RULES_1_TO_5 + "\n" + _RULE6_V1_TEXT)

_RULE6_V2_TEXT = """6. Marketing-to-preference inference and lexical overlap: Product descriptions, advertisements, and reviews written by other customers can establish properties or advertised uses of an item, but cannot independently establish the user's intentions, motivations, preferences, or satisfaction. A recorded interaction establishes that the user interacted with an item; it does not establish why.
Textual or lexical overlap between a claim and an item's marketing or descriptive text is not, by itself, evidence of the user's preference or intention, even when the wording is identical.
For user_preference claims, classify inferences from a single item's marketing or descriptive text to user intent as "insufficient", unless either:
(a) independent user-specific evidence, such as an explicit review or stated preference, supports the claim; or
(b) a sufficiently consistent pattern across multiple independent historical interactions supports the particular interest or preference being asserted. Evaluate the strength and specificity of the claim against the breadth and consistency of that pattern. Repeated interaction may support a demonstrated interest without establishing an explicitly stated preference, motivation, or satisfaction.
For causal_connection claims, historical preferences or interaction patterns alone do not establish why the recommender produced a particular recommendation. Require evidence supporting the asserted recommendation relationship, and do not treat product marketing language as causal evidence.
For user_history claims, product descriptions may identify the historical item, provided the evidence establishes that the item belongs to the user's interaction history.
This rule must not override directly supported target_product attributes: an item description may legitimately support factual claims about that same item."""

# ALSO FAILED its pre-registered dev-set acceptance test (one genuine fix
# offset by one new regression it introduced itself, plus a new control
# regression) -- preserved for the thesis record only. Not used by
# judge_claim() by default; see "RULE 6 EXPERIMENT HISTORY" above.
JUDGE_PROMPT_RULE6_V2_FROZEN = _wrap_prompt(_RUBRIC_RULES_1_TO_5 + "\n" + _RULE6_V2_TEXT)

# Frozen, byte-for-byte copy of the reverted-to-baseline prompt that was
# briefly live between the Rule 6 failures and the Rule 7 adoption --
# identical in content to JUDGE_PROMPT_V1_FROZEN, kept as its own constant
# purely for symmetry with the other frozen historical versions.
_JUDGE_PROMPT_REVERTED_BASELINE_FROZEN = _wrap_prompt(_RUBRIC_RULES_1_TO_5)

_RULE7_CAUSAL_TEXT = """6. Causal attribution rule: For causal_connection claims asserting that a recommendation was made because of, based on, or driven by a user's historical interests or interactions, do not classify the claim as supported solely because the historical item and recommended item share a category, attribute, or theme. Require evidence connecting the asserted historical influence to the specific recommendation. If that connection is absent, classify the claim as insufficient, not contradicted. Do not apply this rule to claims that merely describe historical interactions, demonstrated interests, or factual target-product attributes."""

# ADOPTED -- validated per "RULE 7: ADOPTED" above (dev-set pass + an
# independent 60-case confirmation showing a well-powered +30-point gain on
# causal_connection claims, 0 regressions there, against one confirmed
# narrow side effect outside the rule's stated scope, reported as an
# explicit trade-off rather than a clean pass). Frozen here so any future
# rubric change still has an immutable reference to this exact version;
# JUDGE_PROMPT below is set to this same content and IS the live default.
JUDGE_PROMPT_RULE7_FROZEN = _wrap_prompt(_RUBRIC_RULES_1_TO_5 + "\n" + _RULE7_CAUSAL_TEXT)

# Live rubric used by judge_claim() by default. ADOPTED as Rule 7 -- see
# "RULE 7: ADOPTED" above. This is the first rubric change in this entire
# investigation (two failed Rule 6 revisions, a failed GPT-4.1
# substitution, then Rule 7) to pass its own pre-registered validation.
JUDGE_PROMPT = _wrap_prompt(_RUBRIC_RULES_1_TO_5 + "\n" + _RULE7_CAUSAL_TEXT)


def _format_evidence_block(evidence_items: List[Dict]) -> str:
    """Renders both text-bearing AND bare-ID-only evidence entries -- bare
    IDs (item_id set, text empty) used to be silently dropped here, which
    meant the judge never even saw them and fell back to the blanket
    empty-evidence short-circuit in judge_claim below. They are now shown
    explicitly, so the judge can apply rubric rule 5 (narrow history-
    membership claims only) instead of never seeing the evidence at all.
    """
    lines = []
    for e in evidence_items:
        if e.get("text"):
            lines.append(f"[{e['id']}] {e['text'][:400]}")
        elif e.get("item_id"):
            lines.append(f"[{e['id']}] (item id only, no description text shown: {e['item_id']})")
    return "\n".join(lines) if lines else "(none available)"


def validate_evidence_id(evidence_id: Optional[str], permitted_evidence: List[Dict]) -> bool:
    """Mandatory source-consistency check: does the judge's cited evidence_id
    actually exist in the list it was shown? An LLM judge can hallucinate an
    id (or echo one from a different claim's evidence in the same session) --
    this must be checked programmatically, not assumed. Returns True only if
    evidence_id is None (a legitimate "no single item applies" answer) or
    matches a real permitted entry.
    """
    if evidence_id is None:
        return True
    return any(e["id"] == evidence_id for e in permitted_evidence)


def judge_claim(
    client, claim_text: str, claim_type: str, permitted_evidence: List[Dict],
    model: str = "gpt-4o-mini", max_retries: int = 4, prompt_template: Optional[str] = None,
) -> Dict:
    """permitted_evidence: the flat list of evidence items this ONE call is
    allowed to cite -- caller (run_claim_evaluation.py) decides which
    evidence view (record vs prompt) to pass in, since that decision depends
    on claim_type and is made once per claim, potentially twice (record AND
    prompt) for user-type claims.

    prompt_template: defaults to the live JUDGE_PROMPT (current rubric).
    Overridable so compare_judge_versions.py can run an older frozen prompt
    (e.g. JUDGE_PROMPT_V1_FROZEN) against identical inputs for a side-by-side
    before/after comparison -- normal callers (run_claim_evaluation.py) never
    pass this and get the current rubric as before.
    """
    if claim_type == "other":
        return {"judgement": "unverifiable", "evidence_id": None, "evidence_id_valid": True,
                "rationale": "Generic/non-factual claim, not sent to the judge."}

    if not permitted_evidence:
        return {"judgement": "insufficient", "evidence_id": None, "evidence_id_valid": True,
                "rationale": "No permitted evidence available at all to check this claim against."}

    evidence_block = _format_evidence_block(permitted_evidence)
    prompt = (prompt_template or JUDGE_PROMPT).format(claim_text=claim_text, claim_type=claim_type, evidence_block=evidence_block)

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            judgement = parsed.get("judgement")
            if judgement not in JUDGEMENTS:
                judgement = "unverifiable"
            evidence_id = parsed.get("evidence_id")
            valid = validate_evidence_id(evidence_id, permitted_evidence)
            return {
                "judgement": judgement,
                "evidence_id": evidence_id if valid else None,
                "evidence_id_valid": valid,
                "rationale": parsed.get("rationale", "") + ("" if valid else " [WARNING: judge cited a non-existent evidence_id; discarded]"),
            }
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Claim judging failed after {max_retries} attempts: {last_error}")


def ig_reference_alignment(claim_item_id: Optional[str], influential_item_ids: List[str]) -> bool:
    """Renamed from an earlier draft's "causal_claim_ig_support" after review:
    this checks REFERENCE alignment only -- does the historical item a
    causal_connection claim cites also appear among the user's IG-attributed
    influential items? It does NOT establish that the explanation correctly
    describes WHY that item mattered, so it must never be reported or
    discussed as a causal-faithfulness measure. The existing counterfactual
    masking experiment (src/eval/faithfulness.py) remains the primary
    behavioural faithfulness test; this is a complementary, much weaker,
    textual cross-check.
    """
    return claim_item_id in influential_item_ids if claim_item_id else False
