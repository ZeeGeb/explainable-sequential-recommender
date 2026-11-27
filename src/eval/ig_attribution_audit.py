# file: src/eval/ig_attribution_audit.py
"""
Analysis B, Experiment 1: audits the Integrated Gradients attribution
pipeline itself (src/explain/attribution.py), independent of anything
downstream (claims, explanations, alignment). Four checks, all against the
frozen trained SASRec checkpoint, reusing the exact embedding-construction
and ExplainedSASRec wrapper src/explain/attribution.py already uses (not a
reimplementation):

  1. Convergence delta (completeness axiom). Captum's IntegratedGradients
     already computes this on every call -- the gap between
     sum(attributions) and F(real_input) - F(baseline) -- but
     src/explain/attribution.py's production code discards it
     (`attributions, _ = ig.attribute(...)`, line 56). This script keeps it,
     at the production step count (32) and a larger one (128), and ALSO
     independently recomputes F(real_input) - F(baseline) via two direct
     forward passes, to cross-check that Captum's returned delta is being
     interpreted correctly by this audit, not just trusted blindly.

  2. Step-count stability. Does ig_steps=32 (the value every config in this
     project uses, never varied) give the SAME top-3 "influential" items as
     a much larger step count? This is the practically relevant question --
     this thesis only ever uses the top-3 RANKING, not the raw attribution
     values, so ranking stability matters more than tight numeric
     completeness.

  3. Signed vs. magnitude attribution. Production ranking sums |attribution|
     across embedding dims (attribution.py line 65) -- a position whose
     embedding dimensions have large offsetting positive/negative components
     would rank as "influential" under this convention even though its NET
     effect on the score is near zero. This recomputes a SIGNED sum (no abs)
     over the exact same per-dimension attribution tensor and reports how
     often the top-3 by each convention disagree. Does not establish which
     convention is "correct" -- reports the disagreement rate as a finding
     to interpret in the thesis, not a verdict.

  4. Embedding-reconstruction fidelity + padding correctness + history-
     truncation sensitivity -- three separate things, not one "padding
     invariance" property. attribution.py builds input_embeds by hand
     (item_emb*sqrt(emb_dim) +
     pos_emb(positions)) rather than calling SASRec.log2feats, specifically
     so Captum can interpolate in embedding space -- but that means it's a
     manually duplicated copy of log2feats's first step, which could
     silently desync from the real model if either is ever edited without
     the other (flagged explicitly in attribution.py's own comment). The
     direct test: does ExplainedSASRec.forward() on the hand-built
     input_embeds produce the EXACT SAME score as calling the model's own
     SASRec.score_items() on the raw integer seq_ids, end to end? If yes, IG
     is attributing against exactly what the model actually sees; if not,
     it's silently attributing against a different computation. Separately,
     padding correctness confirms padding positions always receive ~0 raw
     attribution before attribution.py's -inf masking trick hides them from
     top-m selection. Separately again -- and NOT an invariance test, despite
     earlier framing to the contrary -- a history-truncation sensitivity
     check compares attribution on a shared tail of real items between a
     user's full history and a truncated version. This DELIBERATELY changes
     the user's information context (fewer real interactions are visible to
     the model), so attribution shifts on the shared tail are EXPECTED, not
     a defect signal; a causal-attention model's later-position
     representations legitimately depend on everything causally before them.
     Reported alongside the target-score change under both configurations,
     since the two quantities measure different things (net score effect of
     the context change vs. how attribution redistributes among survivors)
     and neither establishes a threshold for the other -- this is a
     descriptive context-sensitivity observation, not a pass/fail check.

A small convergence delta is a necessary sanity check on the attribution
mechanism, NOT evidence of causal faithfulness -- that is what Experiments 3
and 4 (counterfactual masking) test. This script makes no faithfulness claim
of its own.

Does NOT touch claims.jsonl/claims_rule7.jsonl or anything in
src/eval/semantic/ -- entirely independent of the semantic evaluation.
Does NOT need OPENAI_API_KEY -- needs the trained SASRec checkpoint and GPU/
model access instead, so this runs on SageMaker, same reason every GPU-bound
script in this project does.

Usage:
    python -m src.eval.ig_attribution_audit \\
        --config configs/beauty_dev.yaml \\
        --user_ids_from results/amazon_beauty_dev_openai_v2/explanations_attribution_retrieval_v2.json \\
        --output results/ig_audit/ig_audit.jsonl \\
        --ig_steps_large 128
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from captum.attr import IntegratedGradients

from collections import Counter

from src.data.sequence import build_user_sequences, build_vocab, load_sequences, pad_sequence, temporal_split
from src.models.sasrec import ExplainedSASRec, SASRec


def load_model(checkpoint_dir: str, device: str) -> SASRec:
    """Same loader as src/generate_explanations.py's load_model() -- duplicated
    rather than imported, since that module's top-level imports pull in the
    LLM generator stack (transformers etc.), an unrelated and much heavier
    dependency this audit script has no need for.
    """
    checkpoint_dir = Path(checkpoint_dir)
    with open(checkpoint_dir / "sasrec_config.json") as f:
        model_cfg = json.load(f)
    model = SASRec(
        num_items=model_cfg["num_items"], seq_len=model_cfg["seq_len"], emb_dim=model_cfg["emb_dim"],
        n_heads=model_cfg["n_heads"], n_layers=model_cfg["n_layers"], dropout=model_cfg["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_dir / "sasrec.pt", map_location=device))
    model.eval()
    return model

TRUNCATION_SENSITIVITY_MIN_REAL_ITEMS = 16  # need enough real items to leave a meaningful shared tail after truncation
TRUNCATION_SENSITIVITY_RETAINED_REAL_ITEMS = 8  # size of the shared tail compared across the two padding amounts
PAD_ATTRIBUTION_EPSILON_FACTOR = 1e-3  # pad-position attribution must be this fraction of mean non-pad magnitude or less
SIGNED_NEAR_ZERO_FACTOR = 0.1  # a position's signed contribution counts as "near zero" if |signed| is below this fraction of that user's mean non-pad |signed| value


# ---------------------------------------------------------------------------
# Core IG computation -- mirrors src/explain/attribution.py's
# integrated_gradients_attribution() exactly (same embedding construction,
# same ExplainedSASRec wrapper, same baseline), but keeps BOTH the
# convergence delta and the signed (non-abs) per-position sum, neither of
# which the production function exposes.
# ---------------------------------------------------------------------------

def compute_ig(model: SASRec, seq_ids: List[int], target_item: int, device: str, n_steps: int) -> Dict:
    model.eval()
    seq_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
    positions = torch.arange(1, len(seq_ids) + 1, device=device).unsqueeze(0)
    positions = positions * seq_t.ne(0).long()
    with torch.no_grad():
        input_embeds = model.item_emb(seq_t) * (model.emb_dim ** 0.5) + model.pos_emb(positions)

    explainer = ExplainedSASRec(model).to(device)
    ig = IntegratedGradients(explainer)
    baseline = torch.zeros_like(input_embeds)
    target_t = torch.tensor([target_item], device=device)

    attributions, convergence_delta = ig.attribute(
        inputs=input_embeds,
        baselines=baseline,
        target=None,
        additional_forward_args=(target_t,),
        n_steps=n_steps,
        return_convergence_delta=True,
    )

    with torch.no_grad():
        real_score = explainer(input_embeds, target_t).item()
        baseline_score = explainer(baseline, target_t).item()

    attributions_np = attributions.squeeze(0).detach().cpu().numpy()  # [seq_len, emb_dim]
    magnitude = np.abs(attributions_np).sum(axis=-1)  # production convention
    signed = attributions_np.sum(axis=-1)  # no abs -- net signed contribution

    # Cross-check Captum's own convergence delta against an independent
    # manual completeness computation, so this audit isn't just trusting
    # Captum's return value without verifying the interpretation is right.
    manual_total = attributions_np.sum()
    manual_completeness_gap = manual_total - (real_score - baseline_score)

    # Embedding-reconstruction fidelity: does the hand-built input_embeds
    # path (which IG attributes against) score IDENTICALLY to the model's
    # own real score_items() call on the raw integer seq_ids? A nonzero gap
    # here means IG is attributing against an input the model never
    # actually sees (see module docstring, check 4).
    with torch.no_grad():
        model_own_score = model.score_items(seq_t, target_t).item()
    embedding_reconstruction_gap = real_score - model_own_score

    return {
        "real_score": real_score, "baseline_score": baseline_score,
        "magnitude": magnitude.tolist(), "signed": signed.tolist(),
        "captum_convergence_delta": convergence_delta.item(),
        "manual_completeness_gap": float(manual_completeness_gap),
        "embedding_reconstruction_gap": float(embedding_reconstruction_gap),
    }


def top_m_positions(scores: List[float], seq_ids: List[int], m: int) -> List[int]:
    """Same non-pad-only top-m selection as attribution.py's production code."""
    masked = np.array([s if seq_ids[i] != 0 else -np.inf for i, s in enumerate(scores)])
    return np.argsort(-masked)[:m].tolist()


def jaccard(a: List[int], b: List[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def signed_distribution(signed: List[float], seq_ids: List[int], top_positions: List[int]) -> Dict:
    """Breaks the signed (non-abs) per-position contributions into positive /
    negative / near-zero, both overall (every non-pad position) and
    restricted to the top-3-by-MAGNITUDE positions specifically -- the
    latter directly answers "of the items this thesis's pipeline actually
    labels influential_item_ids and feeds to the generator, what fraction
    have a net-NEGATIVE signed contribution to the score" (i.e. would, if
    anything, increase the score if removed -- directly relevant to not
    assuming masking must decrease the score in Experiments 3/4).
    """
    non_pad_signed = [signed[i] for i in range(len(seq_ids)) if seq_ids[i] != 0]
    mean_abs = float(np.mean(np.abs(non_pad_signed))) if non_pad_signed else 0.0
    eps = SIGNED_NEAR_ZERO_FACTOR * mean_abs

    def classify(v: float) -> str:
        if abs(v) <= eps:
            return "near_zero"
        return "positive" if v > 0 else "negative"

    overall = Counter(classify(v) for v in non_pad_signed)
    top = Counter(classify(signed[p]) for p in top_positions)
    n_overall, n_top = len(non_pad_signed), len(top_positions)

    return {
        "overall_positive_frac": overall["positive"] / n_overall if n_overall else None,
        "overall_negative_frac": overall["negative"] / n_overall if n_overall else None,
        "overall_near_zero_frac": overall["near_zero"] / n_overall if n_overall else None,
        "top3_magnitude_positive_frac": top["positive"] / n_top if n_top else None,
        "top3_magnitude_negative_frac": top["negative"] / n_top if n_top else None,
        "top3_magnitude_near_zero_frac": top["near_zero"] / n_top if n_top else None,
    }


# ---------------------------------------------------------------------------
# Checks 1-3: convergence, step-count stability, signed-vs-magnitude
# ---------------------------------------------------------------------------

def audit_user(model: SASRec, seq_ids: List[int], target_item: int, device: str, n_steps_small: int, n_steps_large: int, topm: int) -> Dict:
    small = compute_ig(model, seq_ids, target_item, device, n_steps_small)
    large = compute_ig(model, seq_ids, target_item, device, n_steps_large)

    top3_magnitude_small = top_m_positions(small["magnitude"], seq_ids, topm)
    top3_magnitude_large = top_m_positions(large["magnitude"], seq_ids, topm)
    top3_signed_small = top_m_positions(small["signed"], seq_ids, topm)  # ranks by signed value directly -- most positive first

    score_scale = abs(small["real_score"]) if small["real_score"] != 0 else 1e-8
    signed_dist = signed_distribution(small["signed"], seq_ids, top3_magnitude_small)

    return {
        "n_real_items": sum(1 for s in seq_ids if s != 0),
        "real_score": small["real_score"], "baseline_score": small["baseline_score"],
        "embedding_reconstruction_gap": small["embedding_reconstruction_gap"],
        "signed_distribution": signed_dist,
        f"convergence_delta_steps{n_steps_small}": small["captum_convergence_delta"],
        f"convergence_delta_steps{n_steps_large}": large["captum_convergence_delta"],
        f"relative_convergence_delta_steps{n_steps_small}": small["captum_convergence_delta"] / score_scale,
        f"relative_convergence_delta_steps{n_steps_large}": large["captum_convergence_delta"] / score_scale,
        f"manual_completeness_gap_steps{n_steps_small}": small["manual_completeness_gap"],
        "top3_magnitude_small_steps": top3_magnitude_small,
        "top3_magnitude_large_steps": top3_magnitude_large,
        "jaccard_magnitude_small_vs_large_steps": jaccard(top3_magnitude_small, top3_magnitude_large),
        "top3_signed_small_steps": top3_signed_small,
        "jaccard_signed_vs_magnitude_small_steps": jaccard(top3_signed_small, top3_magnitude_small),
    }


# ---------------------------------------------------------------------------
# Check 4b: history-truncation sensitivity (a supplementary context-
# sensitivity OBSERVATION, not a padding-invariance test -- see module
# docstring; this deliberately changes the user's information context, so
# attribution shifts here are expected, not a defect signal).
# ---------------------------------------------------------------------------

def audit_history_truncation_sensitivity(model: SASRec, full_hist: List[int], target_item: int, device: str, seq_len: int, n_steps: int) -> Optional[Dict]:
    """full_hist: unpadded, chronological, vocabulary-index-encoded real items
    (train_seq[uid][-seq_len:], same as everywhere else in this codebase).
    Truncates to a shorter shared tail and compares attribution on the
    shared real items between the full-length and truncated versions.

    NOT an invariance test and NOT a padding test: this removes
    TRUNCATION_SENSITIVITY_MIN_REAL_ITEMS-minus-TRUNCATION_SENSITIVITY_RETAINED_REAL_ITEMS
    genuine real historical interactions from the model's causal context --
    it is a deliberate information-context change, not a padding-amount
    change. Under causal self-attention, a later position's representation
    legitimately depends on everything causally before it, so the shared
    tail's attribution is NOT expected to match between the two history
    lengths. The two reported quantities (target-score change vs. shared-
    tail attribution change) measure different things -- net effect of the
    context change on the prediction vs. how attribution redistributes among
    surviving positions -- and neither establishes a threshold for judging
    the other; both are reported descriptively, not as a pass/fail pair.
    Separately (not context-dependent), this also confirms padding positions
    get ~0 raw attribution in both configurations -- the thing attribution.py's
    -inf masking trick hides is confirmed to already be near-zero.
    """
    if len(full_hist) < TRUNCATION_SENSITIVITY_MIN_REAL_ITEMS:
        return None
    k = TRUNCATION_SENSITIVITY_RETAINED_REAL_ITEMS
    truncated_hist = full_hist[-k:]

    full_seq = pad_sequence(full_hist, seq_len)
    truncated_seq = pad_sequence(truncated_hist, seq_len)

    full_result = compute_ig(model, full_seq, target_item, device, n_steps)
    truncated_result = compute_ig(model, truncated_seq, target_item, device, n_steps)

    # The shared tail occupies the LAST k real-item slots in both -- i.e.
    # the last k non-pad positions of each padded array (equivalently,
    # positions seq_len-k .. seq_len-1, since both are fully right-aligned
    # and k <= both histories' real-item counts).
    shared_positions = list(range(seq_len - k, seq_len))
    full_signed_tail = [full_result["signed"][p] for p in shared_positions]
    trunc_signed_tail = [truncated_result["signed"][p] for p in shared_positions]
    full_magnitude_tail = [full_result["magnitude"][p] for p in shared_positions]
    trunc_magnitude_tail = [truncated_result["magnitude"][p] for p in shared_positions]

    max_abs_signed_diff = max(abs(a - b) for a, b in zip(full_signed_tail, trunc_signed_tail))
    max_abs_magnitude_diff = max(abs(a - b) for a, b in zip(full_magnitude_tail, trunc_magnitude_tail))

    # The missing piece for judging whether the shared-tail shift is
    # PROPORTIONATE to how much genuine context actually changed, rather
    # than being disproportionate to it: how much did the target score
    # itself move when the earlier (len(full_hist)-k) real interactions
    # were dropped from the model's causal context?
    n_items_dropped = len(full_hist) - k
    score_diff = full_result["real_score"] - truncated_result["real_score"]
    score_scale = abs(full_result["real_score"]) if full_result["real_score"] != 0 else 1e-8

    # Pad-position attribution should be ~0 in both variants, before the
    # -inf masking trick that hides it from top-m selection -- verifies
    # that trick is masking an already-near-zero signal, not a real one.
    non_pad_mean_magnitude = float(np.mean([m for i, m in enumerate(full_result["magnitude"]) if full_seq[i] != 0]))
    pad_magnitudes = [full_result["magnitude"][i] for i in range(seq_len) if full_seq[i] == 0]
    max_pad_magnitude = max(pad_magnitudes) if pad_magnitudes else 0.0
    pad_attribution_negligible = max_pad_magnitude <= PAD_ATTRIBUTION_EPSILON_FACTOR * non_pad_mean_magnitude

    return {
        "n_real_items_full": len(full_hist), "n_real_items_truncated": k,
        "n_real_items_dropped_from_context": n_items_dropped,
        "real_score_full": full_result["real_score"], "real_score_truncated": truncated_result["real_score"],
        "score_diff_full_minus_truncated": score_diff,
        "relative_score_diff": score_diff / score_scale,
        "max_abs_signed_diff_shared_tail": max_abs_signed_diff,
        "max_abs_magnitude_diff_shared_tail": max_abs_magnitude_diff,
        "relative_max_abs_signed_diff_shared_tail": max_abs_signed_diff / score_scale,
        "shared_tail_signed_full": full_signed_tail, "shared_tail_signed_truncated": trunc_signed_tail,
        "shared_tail_magnitude_full": full_magnitude_tail, "shared_tail_magnitude_truncated": trunc_magnitude_tail,
        "non_pad_mean_magnitude_full": non_pad_mean_magnitude,
        "max_pad_magnitude_full": max_pad_magnitude,
        "pad_attribution_negligible": pad_attribution_negligible,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def load_user_target_map(path: str) -> Dict[str, str]:
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    return {r["user_id"]: r["target_item_id"] for r in records}


def check_target_consistency(target_idx: int, idx2item: Dict[int, str], stored_target_item_id: Optional[str]) -> Dict:
    """Bookkeeping check, not an attribution check: confirms the vocabulary
    index IG is computing attribution FOR (test_target[uid], reconstructed
    independently from the processed CSV) resolves, via idx2item, to the
    SAME real item id the saved explanation file already claims as
    target_item_id for this user. A mismatch here would mean IG is silently
    explaining a DIFFERENT recommendation than the one the downstream
    explanation/claims pipeline is actually talking about -- an id-mapping
    bug, not an attribution-quality question.
    """
    resolved = idx2item.get(target_idx)
    return {
        "resolved_target_item_id": resolved,
        "stored_target_item_id": stored_target_item_id,
        "match": resolved is not None and resolved == stored_target_item_id,
    }


def write_manifest(out_path: Path, config_path: str, n_steps_small: int, n_steps_large: int) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": config_path, "ig_steps_small": n_steps_small, "ig_steps_large": n_steps_large,
        "attribution_source_sha256": hashlib.sha256(Path("src/explain/attribution.py").read_bytes()).hexdigest(),
    }
    with open(out_path.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--user_ids_from", required=True, help="an existing explanations_*.json to source the user_id list from")
    parser.add_argument("--output", required=True)
    parser.add_argument("--ig_steps_large", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seq_len = cfg["model"]["seq_len"]
    topm = cfg["explanation"]["top_m_influential"]
    ig_steps_small = cfg["explanation"]["ig_steps"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    idx2item = {v: k for k, v in item2idx.items()}
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], args.device)

    user_target_map = load_user_target_map(args.user_ids_from)
    user_ids = list(user_target_map.keys())
    print(f"Auditing {len(user_ids)} users (ig_steps={ig_steps_small} vs {args.ig_steps_large})")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(out_path, args.config, ig_steps_small, args.ig_steps_large)

    records = []
    for uid in user_ids:
        if uid not in train_seq or uid not in test_target:
            print(f"WARNING: {uid} not found in reconstructed sequences, skipping")
            continue
        full_hist = train_seq[uid][-seq_len:]
        seq_ids = pad_sequence(full_hist, seq_len)
        target_idx = test_target[uid]

        record = {"user_id": uid, "target_item_idx": target_idx}
        record["target_consistency"] = check_target_consistency(target_idx, idx2item, user_target_map.get(uid))
        record.update(audit_user(model, seq_ids, target_idx, args.device, ig_steps_small, args.ig_steps_large, topm))
        padding_check = audit_history_truncation_sensitivity(model, full_hist, target_idx, args.device, seq_len, ig_steps_small)
        record["history_truncation_sensitivity"] = padding_check
        records.append(record)

    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    # Summary
    recon_gaps = [r["embedding_reconstruction_gap"] for r in records]
    rel_deltas_small = [r[f"relative_convergence_delta_steps{ig_steps_small}"] for r in records]
    rel_deltas_large = [r[f"relative_convergence_delta_steps{args.ig_steps_large}"] for r in records]
    jaccards_step = [r["jaccard_magnitude_small_vs_large_steps"] for r in records]
    jaccards_sign = [r["jaccard_signed_vs_magnitude_small_steps"] for r in records]
    truncation_checked = [r["history_truncation_sensitivity"] for r in records if r["history_truncation_sensitivity"] is not None]
    target_matches = [r["target_consistency"]["match"] for r in records]
    top3_neg_fracs = [r["signed_distribution"]["top3_magnitude_negative_frac"] for r in records if r["signed_distribution"]["top3_magnitude_negative_frac"] is not None]
    top3_pos_fracs = [r["signed_distribution"]["top3_magnitude_positive_frac"] for r in records if r["signed_distribution"]["top3_magnitude_positive_frac"] is not None]
    top3_zero_fracs = [r["signed_distribution"]["top3_magnitude_near_zero_frac"] for r in records if r["signed_distribution"]["top3_magnitude_near_zero_frac"] is not None]

    print(f"\nWrote {len(records)} audit records to {out_path}")
    print(f"Target consistency (resolved test_target vs. stored target_item_id): "
          f"{sum(target_matches)}/{len(target_matches)} match"
          + ("" if all(target_matches) else "  <-- MISMATCH FOUND, investigate before trusting any other result"))
    print(f"Signed-contribution breakdown of the production top-3 magnitude picks (mean across users): "
          f"positive={np.mean(top3_pos_fracs):.3f}  negative={np.mean(top3_neg_fracs):.3f}  near_zero={np.mean(top3_zero_fracs):.3f} "
          f"-- a nonzero 'negative' fraction means some of the items this pipeline currently labels influential_item_ids "
          f"would, if anything, INCREASE the target score if removed, not decrease it.")
    print(f"Embedding-reconstruction fidelity: max |gap| = {np.max(np.abs(recon_gaps)):.8f} "
          f"(mean {np.mean(np.abs(recon_gaps)):.8f}) -- should be ~0 (floating-point only); "
          f"a large value means IG is attributing against an input the model never actually sees.")
    print(f"Mean |relative convergence delta| @ {ig_steps_small} steps: {np.mean(np.abs(rel_deltas_small)):.4f} "
          f"(median {np.median(np.abs(rel_deltas_small)):.4f}, max {np.max(np.abs(rel_deltas_small)):.4f})")
    print(f"Mean |relative convergence delta| @ {args.ig_steps_large} steps: {np.mean(np.abs(rel_deltas_large)):.4f} "
          f"(median {np.median(np.abs(rel_deltas_large)):.4f}, max {np.max(np.abs(rel_deltas_large)):.4f})")
    print(f"Top-3 stability ({ig_steps_small} vs {args.ig_steps_large} steps), mean Jaccard: {np.mean(jaccards_step):.3f} "
          f"(fraction with exact top-3 match: {np.mean([j == 1.0 for j in jaccards_step]):.3f})")
    print(f"Signed-vs-magnitude top-3 agreement, mean Jaccard: {np.mean(jaccards_sign):.3f} "
          f"(fraction with exact top-3 match: {np.mean([j == 1.0 for j in jaccards_sign]):.3f})")
    if truncation_checked:
        print(f"History-truncation sensitivity (NOT padding invariance -- real interactions were removed from context, "
              f"so attribution shifts here are expected; the two numbers below are reported separately and neither "
              f"sets a threshold for the other) checked on {len(truncation_checked)} users with >={TRUNCATION_SENSITIVITY_MIN_REAL_ITEMS} real items:")
        for c in truncation_checked:
            print(f"  dropped {c['n_real_items_dropped_from_context']} real items from context "
                  f"({c['n_real_items_full']} -> {c['n_real_items_truncated']}): "
                  f"target-score change {c['score_diff_full_minus_truncated']:+.4f} "
                  f"(relative {c['relative_score_diff']:+.3f}); "
                  f"shared-tail max |signed attribution diff| {c['max_abs_signed_diff_shared_tail']:.4f} "
                  f"(relative to score scale: {c['relative_max_abs_signed_diff_shared_tail']:.3f})")
        print(f"  max |signed diff| on shared tail: {np.max([c['max_abs_signed_diff_shared_tail'] for c in truncation_checked]):.6f}")
        print(f"  max |magnitude diff| on shared tail: {np.max([c['max_abs_magnitude_diff_shared_tail'] for c in truncation_checked]):.6f}")
        print(f"  pad-attribution-negligible rate (separate from the above -- confirms padding itself, not truncation, behaves correctly): "
              f"{np.mean([c['pad_attribution_negligible'] for c in truncation_checked]):.3f}")
    else:
        print(f"No users had >={TRUNCATION_SENSITIVITY_MIN_REAL_ITEMS} real items -- history-truncation sensitivity check did not run on any user.")
    print("\nReminder: a small convergence delta and stable top-3 ranking are necessary sanity checks on the attribution "
          "mechanism. They do NOT establish that the selected items are causally/behaviourally influential -- see "
          "Experiments 3/4 for that.")


if __name__ == "__main__":
    main()
