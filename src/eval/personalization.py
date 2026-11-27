# file: src/eval/personalization.py
"""
UNSUPPORTED USER-PREFERENCE RATE -- a custom lexical diagnostic, not a
published metric, that catches a specific failure mode: the generator
sometimes infers a user preference from reviews of the TARGET item rather
than from the user's own (IG-selected influential) history. For example, a
user whose influential history is only hand-cream and grooming tape could
get an explanation claiming they "previously purchased Gillette products"
and show "a preference for high-quality shaving tools" -- neither claim is
supported by that user's history; it was read off reviews of the
recommended razor blades instead.

This metric is deliberately scoped narrower than groundedness
(src/eval/groundedness.py): it does not ask "is every claim supported by
SOME evidence" -- it asks "when the explanation makes a claim specifically
about the USER's preferences/history, is that claim supported by the
user's OWN evidence (the influential history text), as opposed to being
read off evidence about the target item instead". A personalization claim
grounded in target-item reviews is exactly the failure this is meant to
catch, so target evidence is deliberately excluded from the support check.

Method (tokenization reused from groundedness.py, so the two are built from
the same content-word definition; the overlap RULE is deliberately
different, see below):
  1. Split the explanation into clauses.
  2. A clause is a "personalization claim" if it matches PERSONALIZATION_RE
     (phrases like "your past preference for...", "you have previously...",
     "aligns with your history", etc.) -- i.e. it explicitly asserts
     something about the user's history/preferences, not just about the
     item.
  3. A personalization clause counts as "supported" if it shares AT LEAST
     ONE content word with the user's OWN evidence text (influential-history
     item texts -- NOT the retrieved target-item evidence). This is a
     presence check, not groundedness.py's overlap-RATIO check against
     `overlap_threshold`: personalization clauses carry more generic
     template framing ("aligns with your previous interests in high-
     quality...") than the factual clauses groundedness.py's ratio was
     calibrated against, so a genuinely-supported clause can share only 1-2
     content words out of ten and still fall below any reasonable ratio
     threshold. A presence check asks the question this metric actually
     needs answered -- is the claim connected to ANY real concept from the
     user's own history, at all -- rather than what fraction of the
     clause's wording happens to be topical.
  4. unsupported_user_preference_rate = fraction of personalization clauses
     with zero shared content words, among explanations that make at least
     one such claim. Explanations with no personalization claim at all are
     excluded from the rate's denominator (there is nothing to check), and
     the count of such records is reported alongside the rate so the
     denominator shift is visible rather than hidden.

Known limitations (same family as groundedness.py's): (a) the trigger
regex is a fixed set of phrasings and will miss personalization claims
phrased unusually, understating the problem; (b) like groundedness, this is
purely lexical with no stemming/lemmatization, so a true paraphrase of the
user's real history (e.g. "items for nail care" instead of "nail polish",
or "polish" vs "polishes") can under-score as unsupported even when the
claim is in fact correct; (c) the presence check is deliberately permissive
in the opposite direction -- a single incidental shared word (e.g. a generic
category term appearing on both sides by chance) counts as "supported" even
if the specific claim made goes beyond what that word alone establishes.
Interpret this alongside manual/human review, not as a standalone
correctness measure.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from src.eval.groundedness import _content_words, _split_clauses

PERSONALIZATION_RE = re.compile(
    r"\byour\s+(past|previous|prior|historical)\s+"
    r"(preference|preferences|interest|interests|purchase|purchases|interaction|interactions|choice|choices)\b"
    r"|\byou\s+(have\s+|'ve\s+)?(previously|already)?\s*"
    r"(shown|demonstrated|indicated|expressed|purchased|bought|used|engaged|interacted)\b"
    r"|\baligns?\s+with\s+your\b"
    r"|\bbased\s+on\s+your\s+(past|previous|history|preferences|interests)\b"
    r"|\byour\s+history\b"
    r"|\b(past|previous)\s+(interactions?|purchases?|preferences?)\b"
    r"|\bsimilar\s+items?\s+you(?:'ve|\s+have)?\s+(purchased|bought|interacted)\b",
    re.IGNORECASE,
)


def personalization_support(explanation: str, user_evidence_texts: List[str]) -> Dict:
    user_words = set()
    for t in user_evidence_texts:
        user_words.update(_content_words(t))

    clauses = _split_clauses(explanation)
    personalization_clauses = [c for c in clauses if PERSONALIZATION_RE.search(c)]

    if not personalization_clauses:
        return {
            "has_personalization_claim": False,
            "unsupported_user_preference_rate": None,
            "n_personalization_clauses": 0,
        }

    # presence check, not an overlap-ratio threshold -- see module docstring
    supported = [any(w in user_words for w in _content_words(clause)) for clause in personalization_clauses]
    return {
        "has_personalization_claim": True,
        "unsupported_user_preference_rate": 1.0 - (sum(supported) / len(supported)),
        "n_personalization_clauses": len(personalization_clauses),
    }


def corpus_unsupported_user_preference_rate(
    explanations: List[str], user_evidence_lists: List[List[str]]
) -> Dict[str, Optional[float]]:
    if len(explanations) != len(user_evidence_lists):
        raise ValueError("explanations and user_evidence_lists must be the same length")

    results = [
        personalization_support(e, uv)
        for e, uv in zip(explanations, user_evidence_lists)
    ]
    with_claims = [r for r in results if r["has_personalization_claim"]]

    if not with_claims:
        return {
            "unsupported_user_preference_rate": None,
            "n_with_personalization_claim": 0,
            "n_total": len(results),
        }

    rate = sum(r["unsupported_user_preference_rate"] for r in with_claims) / len(with_claims)
    return {
        "unsupported_user_preference_rate": rate,
        "n_with_personalization_claim": len(with_claims),
        "n_total": len(results),
    }
