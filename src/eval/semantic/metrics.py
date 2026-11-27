# file: src/eval/semantic/metrics.py
"""
Aggregate metrics computed from judged claims (output of entailment_judge.py
via run_claim_evaluation.py). Every claim carries TWO judgements:
  - judgement_record: verified against the user's TRUE history/IG items
    (factual correctness)
  - judgement_prompt: verified against ONLY what that explanation's saved
    prompt actually showed (grounding in supplied information)
For target_product claims these are identical by construction (target
evidence is always fully prompt-visible); for user-type claims under v1's
bare-ID-only grounded variants, judgement_prompt is "insufficient" by
construction (no text was ever shown) while judgement_record may still be
"supported" if the claim happens to be factually true -- that gap IS the
central v1-vs-v2 finding, which is why both are tracked rather than one
being treated as redundant.

G_semantic / H_semantic / R_contradiction: computed against EVALUABLE claims
only -- supported + contradicted + insufficient. "Insufficient" claims ARE
evaluable (the evidence was checked, it just didn't settle the question);
only "unverifiable" claims (generically non-factual, never sent to the
judge) are excluded from this denominator, and their count is always
reported alongside so the exclusion is visible, not silent.

UPR / PCR / UER: the personalization-specific metrics, deliberately three
separate numbers rather than one, because a generator could otherwise look
"improved" simply by making fewer personalization claims altogether (the
exact failure mode the lexical unsupported_user_preference_rate metric was
already built to guard against, see src/eval/personalization.py). UPR is
reported BOTH pooled-across-claims and averaged-per-explanation, since
these can differ substantially when explanations carry different numbers of
claims, so conflating them would be ambiguous.

UER_all: the broader, claim-type-agnostic sibling of UER -- fraction of
successfully evaluated explanations containing >=1 insufficient-or-
contradicted claim of ANY type (not just personalization claims).

A claim counts toward "personalization" here if its type is user_history,
user_preference, or causal_connection -- all three make an assertion about
the USER, as opposed to target_product (an assertion about the item only).

explanation_validity_rate: guards against a real risk -- an
explanation with zero evaluable claims (status "ok_no_claims", e.g. "USER
EVIDENCE and recommended item. Please follow instructions.") has an
UNDEFINED G_semantic (nothing to score), which could make a generator that
produces fewer checkable claims look artificially "safe" once G_semantic is
averaged only over outputs that had claims at all -- exactly how GPT-2's
rule-list continuation could otherwise look deceptively clean (0%
high-copy, no contradicted claims) despite being a 100% total failure to
explain anything. validity is a separate, denominator-honest metric: of
ALL attempted outputs (valid, empty, AND failed extraction), what fraction
actually counted as an attempt to explain the recommendation at all.
"""

from __future__ import annotations

from typing import Dict, List, Optional

PERSONALIZATION_CLAIM_TYPES = {"user_history", "user_preference", "causal_connection"}
UNSUPPORTED_JUDGEMENTS = ("contradicted", "insufficient")


def semantic_support_metrics(judgements: List[str]) -> Dict[str, Optional[float]]:
    """judgements: list of judgement strings for any grouping of claims
    (e.g. all judgement_record values in one (model, variant, version)
    group). Call once on judgement_record values and once on
    judgement_prompt values to get G_record/G_prompt respectively.
    """
    S = sum(1 for j in judgements if j == "supported")
    C = sum(1 for j in judgements if j == "contradicted")
    U = sum(1 for j in judgements if j == "insufficient")
    n_unverifiable = sum(1 for j in judgements if j == "unverifiable")
    total = S + U + C
    if total == 0:
        return {
            "G_semantic": None, "H_semantic": None, "R_contradiction": None,
            "n_supported": S, "n_insufficient": U, "n_contradicted": C,
            "n_evaluable": 0, "n_unverifiable": n_unverifiable, "n_total_claims": len(judgements),
        }
    return {
        "G_semantic": S / total, "H_semantic": (U + C) / total, "R_contradiction": C / total,
        "n_supported": S, "n_insufficient": U, "n_contradicted": C,
        "n_evaluable": total, "n_unverifiable": n_unverifiable, "n_total_claims": len(judgements),
    }


def personalization_claim_metrics(claims_by_explanation: Dict[str, List[Dict]], judgement_key: str = "judgement_record") -> Dict[str, Optional[float]]:
    """claims_by_explanation: explanation_id -> list of claim dicts, each
    with "claim_type" and both "judgement_record"/"judgement_prompt".
    judgement_key selects which of the two to score against.
    """
    n_total = len(claims_by_explanation)
    n_with_personalization_claim = 0
    n_with_unsupported_personalization = 0
    all_personalization_judgements = []
    per_explanation_upr = []

    for claims in claims_by_explanation.values():
        pers_claims = [c for c in claims if c["claim_type"] in PERSONALIZATION_CLAIM_TYPES]
        if not pers_claims:
            continue
        n_with_personalization_claim += 1
        verifiable = [c[judgement_key] for c in pers_claims if c[judgement_key] != "unverifiable"]
        all_personalization_judgements.extend(verifiable)
        if verifiable:
            unsupported_here = sum(1 for j in verifiable if j in UNSUPPORTED_JUDGEMENTS)
            per_explanation_upr.append(unsupported_here / len(verifiable))
        if any(j in UNSUPPORTED_JUDGEMENTS for j in verifiable):
            n_with_unsupported_personalization += 1

    pcr = n_with_personalization_claim / n_total if n_total else None
    uer = n_with_unsupported_personalization / n_total if n_total else None

    unsupported = sum(1 for j in all_personalization_judgements if j in UNSUPPORTED_JUDGEMENTS)
    upr_pooled = unsupported / len(all_personalization_judgements) if all_personalization_judgements else None
    upr_averaged = sum(per_explanation_upr) / len(per_explanation_upr) if per_explanation_upr else None

    return {
        "UPR_pooled": upr_pooled, "UPR_averaged": upr_averaged,
        "PCR": pcr, "UER": uer,
        "n_total_explanations": n_total,
        "n_with_personalization_claim": n_with_personalization_claim,
        "n_with_unsupported_personalization": n_with_unsupported_personalization,
        "n_verifiable_personalization_claims": len(all_personalization_judgements),
    }


def uer_all(claims_by_explanation: Dict[str, List[Dict]], judgement_key: str = "judgement_record") -> Dict[str, Optional[float]]:
    """Broader sibling of UER: fraction of explanations with >=1
    insufficient-or-contradicted claim of ANY type, among explanations that
    had at least one evaluable (non-unverifiable) claim at all -- an
    explanation with zero evaluable claims is excluded from the denominator
    rather than silently counted as "clean", since there was nothing to
    evaluate for it.
    """
    n_evaluated = 0
    n_with_unsupported = 0
    for claims in claims_by_explanation.values():
        verifiable = [c[judgement_key] for c in claims if c[judgement_key] != "unverifiable"]
        if not verifiable:
            continue
        n_evaluated += 1
        if any(j in UNSUPPORTED_JUDGEMENTS for j in verifiable):
            n_with_unsupported += 1
    return {
        "UER_all": (n_with_unsupported / n_evaluated) if n_evaluated else None,
        "n_explanations_with_evaluable_claims": n_evaluated,
        "n_explanations_with_unsupported_claim": n_with_unsupported,
    }


def explanation_validity_rate(claims_by_explanation: Dict[str, List[Dict]], n_total_attempted: int) -> Dict[str, Optional[float]]:
    """Validity rubric (frozen before the full run, per external review): an
    attempted output counts as a VALID explanation only if it contains at
    least one claim that actually connects the recommendation to the USER
    -- claim_type in PERSONALIZATION_CLAIM_TYPES (user_history,
    user_preference, or causal_connection). A target_product-only
    explanation (pure product description, no claim about the user) does
    NOT count as valid on its own -- "a valid explanation must contain at
    least one relevant recommendation reason, not merely a product
    description or copied instruction." Explanations with zero extractable
    claims and explanations where extraction itself failed both count
    toward n_total_attempted (the denominator) but never toward the
    numerator.

    n_total_attempted must be the count of DISTINCT explanations attempted
    for this group (ok + ok_no_claims + error), not len(claims_by_explanation)
    -- the latter only contains explanations that had >=1 extracted claim
    and would silently exclude the no-claims/failed cases from the
    denominator, inflating the rate.
    """
    n_valid = sum(
        1 for claims in claims_by_explanation.values()
        if any(c["claim_type"] in PERSONALIZATION_CLAIM_TYPES for c in claims)
    )
    return {
        "explanation_validity_rate": (n_valid / n_total_attempted) if n_total_attempted else None,
        "n_valid_explanations": n_valid,
        "n_total_explanations_attempted": n_total_attempted,
    }
