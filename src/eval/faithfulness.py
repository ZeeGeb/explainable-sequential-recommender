# file: src/eval/faithfulness.py
"""
Faithfulness has two conceptually distinct components, following the
ERASER benchmark's distinction (DeYoung et al. 2020, "ERASER: A Benchmark to
Evaluate Rationalized NLP Models", ACL) between whether a rationale is
referenced/aligned versus whether it actually affects model behaviour:

1. Attribution alignment (`attribution_citation_overlap`): a cheap lexical
   proxy for "does the explanation talk about the items attribution says
   mattered". This is NOT the full faithfulness test -- it only checks
   textual alignment with the attribution result, not whether that result is
   itself behaviourally meaningful. Treat `citation_precision` as one
   component of faithfulness, not a synonym for it. It also has a known
   structural confound: variants shown raw history text verbatim (e.g.
   raw_history) score higher by construction, since they can lexically echo
   that text directly -- not comparable across variants that are shown
   retrieved passages instead.

2. Counterfactual score drop (`counterfactual_score_drop`): the behavioural
   test, directly comparable to ERASER's "comprehensiveness" -- mask the
   purportedly-important input positions, recompute the target score, and
   check whether removing them reduces model confidence more than removing
   an appropriate control set would. Computes three parallel masked scores
   per user: the IG-identified influential positions, a random same-size
   position set, and the lowest-IG-score ("low_attribution") position set.
   The faithfulness claim is Delta_influential > Delta_random/low_attribution
   -- IG-identified positions should matter more to the model's own score
   than arbitrary or deliberately-unimportant ones, not just that masking
   *something* changes the score.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from src.data.sequence import pad_sequence
from src.eval.groundedness import _content_words


def _masked_score(model, seq_ids: List[int], target_t: torch.Tensor, positions: List[int], device: str) -> Optional[float]:
    if not positions:
        return None
    masked_seq = list(seq_ids)
    for p in positions:
        masked_seq[p] = 0
    masked_t = torch.tensor([masked_seq], dtype=torch.long, device=device)
    with torch.no_grad():
        return model.score_items(masked_t, target_t).item()


def counterfactual_score_drop(
    model,
    seq_ids: List[int],
    target_item: int,
    device: str,
    influential_positions: List[int],
    random_positions: Optional[List[int]] = None,
    low_attribution_positions: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Returns original_score plus, for each provided position set ("influential",
    and optionally "random"/"low_attribution"), masked_score_<label>,
    score_drop_<label>, and relative_score_drop_<label>. The faithfulness
    claim being tested is relative_score_drop_influential > the control
    labels' values -- compare these directly rather than reading
    relative_score_drop_influential in isolation."""
    model.eval()
    seq_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
    target_t = torch.tensor([target_item], dtype=torch.long, device=device)
    with torch.no_grad():
        original_score = model.score_items(seq_t, target_t).item()

    out = {"original_score": original_score}
    for label, positions in (
        ("influential", influential_positions),
        ("random", random_positions),
        ("low_attribution", low_attribution_positions),
    ):
        if not positions:
            continue
        masked_score = _masked_score(model, seq_ids, target_t, positions, device)
        drop = original_score - masked_score
        rel_drop = drop / abs(original_score) if abs(original_score) > 1e-8 else 0.0
        out[f"masked_score_{label}"] = masked_score
        out[f"score_drop_{label}"] = drop
        out[f"relative_score_drop_{label}"] = rel_drop
    return out


def attribution_citation_overlap(
    explanation: str,
    influential_evidence_texts: List[str],
    other_evidence_texts: List[str],
) -> Dict[str, float]:
    """Attribution-alignment component of faithfulness only -- see module
    docstring. `citation_precision` is NOT a complete faithfulness score on
    its own; pair it with counterfactual_score_drop's behavioural test."""
    exp_words = set(_content_words(explanation))
    if not exp_words:
        return {"influential_overlap": 0.0, "other_overlap": 0.0, "citation_precision": 0.0}

    influential_words = set()
    for t in influential_evidence_texts:
        influential_words.update(_content_words(t))
    other_words = set()
    for t in other_evidence_texts:
        other_words.update(_content_words(t))

    influential_overlap = len(exp_words & influential_words) / len(exp_words)
    other_overlap = len(exp_words & other_words) / len(exp_words)
    return {
        "influential_overlap": influential_overlap,
        "other_overlap": other_overlap,
        "citation_precision": influential_overlap - other_overlap,
    }


def corpus_faithfulness(records: List[Dict]) -> Dict[str, float]:
    """
    Aggregates per-sample faithfulness dicts (each containing
    "relative_score_drop" and/or "citation_precision") into corpus means.
    """
    if not records:
        return {}
    keys = set()
    for r in records:
        keys.update(r.keys())
    out = {}
    for k in keys:
        vals = [r[k] for r in records if k in r]
        if vals and isinstance(vals[0], (int, float)):
            out[f"mean_{k}"] = sum(vals) / len(vals)
    return out
