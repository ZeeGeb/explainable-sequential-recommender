# file: src/explain/quality_gate.py
"""
Post-generation quality gate for the explanation stage, guarding against two
failure modes prompt instructions alone do not reliably prevent: verbatim
copying of evidence (extractiveness > threshold) and literal prompt/
evidence-structure syntax leaking into the output (e.g. "- Evidence 4:
title: ..." or "review: ...").

This module checks generated text against both failure modes directly and
allows exactly ONE retry with a deterministically perturbed prompt, not
re-sampling the same prompt repeatedly: resampling until the metric happens to
pass would amount to optimizing generation directly against the evaluation
metric. The perturbation removes the single evidence passage responsible for
the most verbatim overlap, appends a stronger anti-copy instruction, and
raises the decoder's repetition_penalty. Both the first-pass outcome and the
retry outcome are recorded by the caller (src/generate_explanations.py) so
first-pass failure rate and retry success rate can be reported as part of the
method, not hidden behind only the final cleaned output.
"""

from __future__ import annotations

import re
from typing import Dict, List

from src.eval.extractiveness import extractiveness_score

_LEAK_RE = re.compile(r"(evidence\s*\d*\s*:\s*title\s*:|review\s*:|you are generating)", re.IGNORECASE)


def has_leak_pattern(text: str) -> bool:
    """Detects literal prompt/evidence-structure syntax leaking into generated
    text (e.g. '- Evidence 4: title: ...', 'review: ...'), or the model
    echoing the prompt's own opening line ('You are generating...') instead
    of answering it."""
    return bool(_LEAK_RE.search(text))


def gate_check(explanation: str, prompt: str, extractiveness_threshold: float = 0.5) -> Dict:
    ext = extractiveness_score(explanation, prompt)
    leak = has_leak_pattern(explanation)
    return {
        "extractiveness": ext,
        "has_leak": leak,
        "passed": ext <= extractiveness_threshold and not leak,
    }


def worst_passage_index(explanation: str, passages: List[str]) -> int:
    """Index of the passage contributing the most verbatim overlap to
    `explanation`, used to decide which single evidence passage to drop on
    retry. Assumes passages is non-empty."""
    scores = [extractiveness_score(explanation, p) if p else 0.0 for p in passages]
    return max(range(len(scores)), key=lambda i: scores[i])


RETRY_INSTRUCTION = (
    "\nIMPORTANT: A previous attempt at this explanation copied text directly from "
    "the evidence instead of explaining it. Do not repeat that mistake. Write the "
    "explanation entirely in your own words, as a human assistant would say it out loud."
)
