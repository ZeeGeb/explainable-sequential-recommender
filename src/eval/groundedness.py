# file: src/eval/groundedness.py
"""
LEXICAL GROUNDEDNESS PROXY -- not a published, named groundedness metric.
This operationalizes the thesis's abstract claim-support formula
(G = |supported claims| / |total claims|) as a lexical content-overlap test,
which the methodology leaves open to the implementer provided it is
documented and non-circular:

  1. Split the explanation into clauses/sentences (= "claims").
  2. For each clause, compute the fraction of its content words (non-stopword
     tokens) that also appear somewhere in the concatenated evidence text.
  3. A clause counts as "supported" if that overlap ratio clears
     `overlap_threshold` (default 0.4 -- an operational choice, not a
     theoretically derived cutoff; see src/eval/groundedness_sensitivity.py
     for a check of whether comparative conclusions change across
     0.2-0.6, and note that a rigorous threshold justification needs
     human-labeled supported/unsupported clauses, which this automatic
     check cannot substitute for).
  4. Groundedness score = fraction of supported clauses.
     Unsupported-claim (hallucination) rate = 1 - groundedness score.

Report this as "explanations were scored with a lexical claim-evidence
support proxy (threshold t=0.4)", not as "groundedness was measured using
the standard groundedness metric" -- there is no single standard one.

Known failure modes: (a) a clause built entirely from
stopwords/short tokens has no checkable content and defaults to "supported"
-- a degenerate-repetition loop made of filler words can score 1.0; (b) this
metric is purely lexical, so copying the evidence verbatim trivially
maximizes overlap and inflates the score (hence src/eval/extractiveness.py
exists as an independent check of HOW the overlap was achieved); (c) the
inverse also holds -- a model that paraphrases well instead of copying will
score LOWER here even when the content is accurate, since paraphrase reduces
raw lexical overlap. Interpret this score only alongside extractiveness,
never in isolation.
"""

from __future__ import annotations

import re
from typing import Dict, List

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "this", "that",
    "these", "those", "and", "or", "but", "if", "then", "so", "to", "of", "in", "on",
    "for", "with", "as", "at", "by", "from", "it", "its", "your", "you", "user", "item",
    "based", "recommended", "recommendation", "because", "since", "their", "has", "have",
    "had", "will", "would", "can", "could", "should", "may", "might", "also", "not", "no",
}

_WORD_RE = re.compile(r"[a-zA-Z]+")


def _content_words(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS and len(w) > 2]


def _split_clauses(explanation: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|;\s*", explanation.strip())
    return [p for p in parts if p.strip()]


def clause_groundedness(explanation: str, evidence_texts: List[str], overlap_threshold: float = 0.4) -> Dict:
    evidence_words = set()
    for t in evidence_texts:
        evidence_words.update(_content_words(t))

    clauses = _split_clauses(explanation)
    if not clauses:
        return {"groundedness": 0.0, "unsupported_claim_rate": 1.0, "clause_scores": []}

    clause_scores = []
    for clause in clauses:
        words = _content_words(clause)
        if not words:
            clause_scores.append(1.0)  # no verifiable content, e.g. connective-only clause
            continue
        overlap = sum(1 for w in words if w in evidence_words) / len(words)
        clause_scores.append(overlap)

    supported = [s >= overlap_threshold for s in clause_scores]
    groundedness = sum(supported) / len(supported)
    return {
        "groundedness": groundedness,
        "unsupported_claim_rate": 1.0 - groundedness,
        "clause_scores": clause_scores,
    }


def corpus_groundedness(explanations: List[str], evidence_lists: List[List[str]], overlap_threshold: float = 0.4) -> Dict[str, float]:
    if len(explanations) != len(evidence_lists):
        raise ValueError("explanations and evidence_lists must be the same length")
    if not explanations:
        return {"groundedness": 0.0, "unsupported_claim_rate": 1.0}

    results = [clause_groundedness(e, ev, overlap_threshold) for e, ev in zip(explanations, evidence_lists)]
    groundedness = sum(r["groundedness"] for r in results) / len(results)
    unsupported = sum(r["unsupported_claim_rate"] for r in results) / len(results)
    return {"groundedness": groundedness, "unsupported_claim_rate": unsupported}
