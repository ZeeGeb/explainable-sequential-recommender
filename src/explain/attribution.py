# file: src/explain/attribution.py
"""
Attribution stage: identifies which positions in a user's history most
influenced the recommendation of a specific target item.

The primary method is Integrated Gradients (Sundararajan et al., 2017) over
the SASRec input embeddings, computed with Captum. Two cheap heuristic
alternatives are also provided (`recency` and `embedding_similarity`) purely
for the ablation study described in the methodology: they let us test whether
attribution-guided evidence selection outperforms naive "most recent" or
"most similar" history-selection rules, isolating what the attribution stage
actually contributes.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from captum.attr import IntegratedGradients

from src.models.sasrec import SASRec, ExplainedSASRec


SIGNED_NEAR_ZERO_FACTOR = 0.1  # mirrors src/eval/ig_attribution_audit.py's SIGNED_NEAR_ZERO_FACTOR exactly


def integrated_gradients_full(
    model: SASRec,
    seq_ids: List[int],
    target_item: int,
    device: str,
    ig_steps: int = 32,
) -> Tuple[List[float], List[float]]:
    """
    Returns (magnitude, signed) -- full per-position arrays (every position,
    not top-m selected), from a SINGLE Captum call. `magnitude` =
    sum(|attribution|) across embedding dims (the production selection
    convention). `signed` = sum(attribution) across embedding dims, no abs
    (net directional contribution).

    This is the ONE place either convention is computed in the production
    (generation) path -- integrated_gradients_attribution() below calls this
    internally for its magnitude-based top-m selection, and
    src/generate_explanations.py calls it directly for Condition D's signed
    lookup. Deliberately IDENTICAL convention to
    src/eval/ig_attribution_audit.py's compute_ig() (same
    attributions_np.sum(axis=-1), no second implementation of "signed
    attribution" that could silently drift from the already-validated
    offline audit -- summing signed embedding-dimension contributions is
    NOT the same thing as just applying a sign to the existing magnitude sum).

    Padding positions are zeroed in both arrays; callers that need a top-m
    argsort over magnitude (which must exclude padding via -inf, not 0, to
    avoid ties) do that themselves -- see integrated_gradients_attribution().
    """
    model.eval()
    seq_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
    # Must match SASRec.log2feats's embedding construction exactly: item
    # embeddings scaled by sqrt(emb_dim), positions 1..seq_len zeroed at
    # padding steps (pos_emb's padding_idx=0) -- otherwise IG would attribute
    # against an input the model never actually sees.
    positions = torch.arange(1, len(seq_ids) + 1, device=device).unsqueeze(0)
    positions = positions * seq_t.ne(0).long()
    with torch.no_grad():
        input_embeds = model.item_emb(seq_t) * (model.emb_dim ** 0.5) + model.pos_emb(positions)

    explainer = ExplainedSASRec(model).to(device)
    ig = IntegratedGradients(explainer)
    baseline = torch.zeros_like(input_embeds)

    attributions, _ = ig.attribute(
        inputs=input_embeds,
        baselines=baseline,
        target=None,
        additional_forward_args=(torch.tensor([target_item], device=device),),
        n_steps=ig_steps,
        return_convergence_delta=True,
    )

    attributions_np = attributions.squeeze(0).detach().cpu().numpy()  # [seq_len, emb_dim]
    magnitude = np.abs(attributions_np).sum(axis=-1)
    signed = attributions_np.sum(axis=-1)
    pad_mask = np.array([seq_ids[i] == 0 for i in range(len(seq_ids))])
    magnitude = np.where(pad_mask, 0.0, magnitude)
    signed = np.where(pad_mask, 0.0, signed)
    return magnitude.tolist(), signed.tolist()


def classify_signed_direction(value: float, non_pad_signed: List[float],
                               near_zero_factor: float = SIGNED_NEAR_ZERO_FACTOR) -> str:
    """Positive/negative/near-zero direction label for a single position's
    signed attribution, using the SAME relative-threshold convention as
    src/eval/ig_attribution_audit.py's signed_distribution() (eps = factor *
    mean(|signed|) over the user's own non-pad positions) -- a position only
    counts as a clear direction if its |signed| clears 10% of this user's
    own typical signed magnitude, not an arbitrary absolute cutoff that
    would mean something different for a user with uniformly small/large
    attributions."""
    mean_abs = float(np.mean(np.abs(non_pad_signed))) if non_pad_signed else 0.0
    eps = near_zero_factor * mean_abs
    if abs(value) <= eps:
        return "unclear"
    return "supports" if value > 0 else "opposes"


def top_m_from_magnitude(magnitude: List[float], seq_ids: List[int], topm: int) -> Tuple[List[int], List[float]]:
    """Returns (top_positions, per_position_scores) -- the `topm` sequence
    indices with the largest magnitude, padding positions excluded via -inf
    masking (not 0, to avoid ties with genuinely-near-zero real positions).
    Factored out of integrated_gradients_attribution() so a caller that
    needs several topm values (e.g. 3 and 10) from the SAME underlying
    attribution computation can call integrated_gradients_full() once and
    derive both selections from its single `magnitude` array, rather than
    paying for a second Captum call that would return numerically identical
    values anyway (IG/Captum has no randomness) -- see
    src/generate_explanations.py for the consolidated call site."""
    token_scores = np.array([
        s if seq_ids[i] != 0 else -np.inf for i, s in enumerate(magnitude)
    ])
    top_positions = np.argsort(-token_scores)[:topm].tolist()
    token_scores = np.where(np.isneginf(token_scores), 0.0, token_scores)
    return top_positions, token_scores.tolist()


def integrated_gradients_attribution(
    model: SASRec,
    seq_ids: List[int],
    target_item: int,
    device: str,
    ig_steps: int = 32,
    topm: int = 3,
) -> Tuple[List[int], List[float]]:
    """
    Returns (top_positions, per_position_scores) where top_positions are the
    `topm` sequence indices with the largest summed-absolute attribution
    toward the score of `target_item`. Unchanged external behavior/signature
    -- now implemented via integrated_gradients_full() + top_m_from_magnitude()
    internally so there is exactly one Captum call path for magnitude
    everywhere in this module. Kept as a single-topm convenience wrapper for
    callers (e.g. src/eval/robustness_check.py) that only need one selection
    and don't care about consolidating multiple IG calls.
    """
    magnitude, _signed = integrated_gradients_full(model, seq_ids, target_item, device, ig_steps)
    return top_m_from_magnitude(magnitude, seq_ids, topm)


def recency_attribution(seq_ids: List[int], topm: int = 3) -> List[int]:
    """Heuristic baseline: the most recent non-padding positions."""
    non_pad_positions = [i for i, v in enumerate(seq_ids) if v != 0]
    return non_pad_positions[-topm:][::-1]


def embedding_similarity_attribution(
    model: SASRec, seq_ids: List[int], target_item: int, device: str, topm: int = 3
) -> List[int]:
    """Heuristic baseline: history positions whose item embedding is most cosine-similar to the target item."""
    non_pad_positions = [i for i, v in enumerate(seq_ids) if v != 0]
    if not non_pad_positions:
        return []
    with torch.no_grad():
        target_vec = model.item_emb(torch.tensor([target_item], device=device))
        hist_ids = torch.tensor([seq_ids[i] for i in non_pad_positions], device=device)
        hist_vecs = model.item_emb(hist_ids)
        sims = F.cosine_similarity(hist_vecs, target_vec.expand_as(hist_vecs), dim=-1)
    order = torch.argsort(-sims).cpu().numpy().tolist()
    ranked_positions = [non_pad_positions[i] for i in order]
    return ranked_positions[:topm]


def get_influential_positions(
    method: str,
    model: SASRec,
    seq_ids: List[int],
    target_item: int,
    device: str,
    ig_steps: int = 32,
    topm: int = 3,
) -> List[int]:
    """Dispatch across attribution strategies compared in the ablation study."""
    if method == "integrated_gradients":
        positions, _ = integrated_gradients_attribution(model, seq_ids, target_item, device, ig_steps, topm)
        return positions
    if method == "recency":
        return recency_attribution(seq_ids, topm)
    if method == "embedding_similarity":
        return embedding_similarity_attribution(model, seq_ids, target_item, device, topm)
    raise ValueError(f"Unknown attribution method: {method}")
