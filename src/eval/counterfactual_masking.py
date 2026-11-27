# file: src/eval/counterfactual_masking.py
"""
Analysis B, Experiment 3: counterfactual evaluation of IG's attribution
against SASRec's own target-item score, on all 100 dev users. Evaluates the
attribution mechanism directly against the model (not against resolver/LLM
explanations), so every user with a reconstructable sequence is usable.

Four conditions, matched to a fixed masking budget of 3 positions each (same
as top_m_influential everywhere else in this project):
  - magnitude_top3: the PRODUCTION IG ranking (sum|attribution| across
    embedding dims, src/explain/attribution.py's convention) -- the
    positions this thesis's pipeline actually calls "influential_item_ids".
  - signed_top3: the top-3 by SIGNED (not abs-summed) attribution -- the
    diagnostic ranking from Experiment 1, included here because Experiment 1
    found a non-trivial fraction of magnitude_top3 picks have a net-negative
    signed contribution; this condition asks whether a stricter,
    net-positive-only selection behaves more like a true "removing this
    helps the recommendation" set.
  - low_attribution_top3: the 3 LOWEST-magnitude non-pad, non-magnitude-top3
    positions (same definition generate_explanations.py already uses for
    its low-attribution control).
  - random_top3: 3 random non-pad positions, redrawn R_RANDOM_REPEATS times
    per user with a dedicated, isolated RNG stream (never entangled with any
    other randomness in the pipeline) and averaged, per the explicit
    "repeat the random condition" requirement -- reduces single-draw noise
    in what is meant to be a noise-floor control.

Two interventions, per condition, per user:
  - deletion_and_reconstruct (PRIMARY): removes the targeted real items from
    the chronological history and re-pads the shorter list. Preserves the
    exact absolute position (and positional embedding) of every surviving
    item MORE RECENT than a removed one; shifts every surviving item OLDER
    than a removed one one slot later (an artificial +1 recency promotion) --
    a known, documented asymmetry, not a flaw this intervention can avoid
    within a fixed-window positional-embedding architecture. Never produces
    an internal pad gap (unlike masking), so never puts the model outside
    its training distribution's structural shape.
  - fixed_position_masking (SENSITIVITY): overwrites the targeted positions
    with the padding token (0), keeping every other position's absolute
    index unchanged. Mechanically simple and position-preserving for ALL
    surviving items (not just the more-recent ones), but creates an internal
    pad gap a real training sequence never contains.
  Agreement between the two is the thing that strengthens a conclusion;
  neither is treated as definitively "correct" on its own.

Primary metric (per the frozen methodological correction): mean paired
SIGNED score change, Delta = original_score - intervened_score, under
deletion_and_reconstruct. Secondary: absolute |Delta|, and the
fixed_position_masking equivalents of both. Does NOT assume Delta > 0 --
Experiment 1 already showed some "influential" positions have net-negative
signed attribution, so removing them could legitimately INCREASE the score.

Does NOT touch the frozen explanation-generation pipeline, claims.jsonl, or
SASRec training -- read-only against the trained checkpoint. Does NOT need
OPENAI_API_KEY -- needs the trained SASRec checkpoint and GPU/model access,
so this runs on SageMaker.

Usage:
    python -m src.eval.counterfactual_masking \\
        --config configs/beauty_dev.yaml \\
        --user_ids_from results/amazon_beauty_dev_openai_v2/explanations_attribution_retrieval_v2.json \\
        --output results/ig_audit/counterfactual_masking.jsonl \\
        --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from src.data.sequence import build_user_sequences, build_vocab, load_sequences, pad_sequence, temporal_split
from src.eval.ig_attribution_audit import compute_ig, load_model, load_user_target_map, top_m_positions
from src.eval.semantic.paired_statistical_comparison import _percentile
from src.models.sasrec import SASRec

TOPM = 3  # DEFAULT matched masking budget, reproducing the frozen primary analysis exactly. Overridable via
          # --topm (e.g. 1, for the single-position sensitivity analysis). The minimum history length for a
          # user to get a full, non-overlapping budget in every condition is structurally 2*topm (the magnitude/
          # signed condition claims topm positions, leaving at least topm more for low_attribution to be
          # disjoint from it). Users below this per-run threshold are evaluated (every raw per-user record is
          # still written) but EXCLUDED from the primary aggregate comparison, with the exclusion count
          # reported explicitly, never silent.
IG_STEPS = 32  # production setting -- Experiment 1 already established ranking stability at this value
RANDOM_REPEATS = 30  # repeated draws, averaged per user, reduce noise attributable to which 3 random
                     # positions happened to be drawn -- modest extra cost relative to IG
RANDOM_SEED_BASE = 20261019  # isolated RNG stream, never entangled with any other randomness in the pipeline
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261019


# ---------------------------------------------------------------------------
# Position selection (all four conditions)
# ---------------------------------------------------------------------------

def low_attribution_positions(magnitude: List[float], seq_ids: List[int], exclude: List[int], m: int) -> List[int]:
    """The m lowest-magnitude non-pad positions, excluding whatever the
    magnitude-top-m condition already claimed -- same definition
    generate_explanations.py uses for its low-attribution control."""
    candidates = [i for i, s in enumerate(seq_ids) if s != 0 and i not in exclude]
    candidates.sort(key=lambda i: magnitude[i])
    return candidates[:m]


def random_positions(seq_ids: List[int], rng: random.Random, m: int) -> List[int]:
    candidates = [i for i, s in enumerate(seq_ids) if s != 0]
    return rng.sample(candidates, min(m, len(candidates)))


# ---------------------------------------------------------------------------
# Interventions
# ---------------------------------------------------------------------------

def score(model: SASRec, seq_ids: List[int], target_item: int, device: str) -> float:
    with torch.no_grad():
        seq_t = torch.tensor([seq_ids], dtype=torch.long, device=device)
        target_t = torch.tensor([target_item], device=device)
        return model.score_items(seq_t, target_t).item()


def masked_score(model: SASRec, seq_ids: List[int], positions: List[int], target_item: int, device: str) -> float:
    """SENSITIVITY intervention: overwrite the targeted positions with the
    padding token, keeping every other position's absolute index (and thus
    positional embedding) unchanged. Creates an internal pad gap a real
    training sequence never contains."""
    masked = list(seq_ids)
    for p in positions:
        masked[p] = 0
    return score(model, masked, target_item, device)


def deletion_score(model: SASRec, full_hist: List[int], positions: List[int], seq_len: int, target_item: int, device: str) -> float:
    """PRIMARY intervention: removes the targeted real items from the
    chronological history and re-pads the shorter list. positions are
    PADDED-ARRAY indices (same convention as magnitude/signed top-m
    selection); converted here to indices within the unpadded real-item list
    (real items are always right-aligned against the fixed seq_len, so
    padded-position p corresponds to real-item index p - (seq_len - len(full_hist))).
    Preserves the exact position of every item MORE RECENT than a removed
    one; shifts items OLDER than a removed one one slot later -- documented,
    asymmetric, not avoidable within this fixed-window architecture.
    """
    offset = seq_len - len(full_hist)
    real_indices_to_remove = {p - offset for p in positions if p >= offset}
    trimmed = [item for i, item in enumerate(full_hist) if i not in real_indices_to_remove]
    reconstructed = pad_sequence(trimmed, seq_len)
    return score(model, reconstructed, target_item, device)


# ---------------------------------------------------------------------------
# Per-user evaluation
# ---------------------------------------------------------------------------

def condition_names(topm: int) -> Dict[str, str]:
    """Canonical condition keys, suffixed by the actual budget used -- so a
    --topm 1 sensitivity run's output is self-documenting (magnitude_top1,
    not a misleading magnitude_top3) without needing a parallel script.
    Passing topm=3 (the default) reproduces the exact key names the frozen
    primary analysis already used.
    """
    return {
        "magnitude": f"magnitude_top{topm}", "signed": f"signed_top{topm}",
        "low_attribution": f"low_attribution_top{topm}", "random": f"random_top{topm}",
    }


def comparison_pairs(topm: int) -> List[Tuple[str, str]]:
    names = condition_names(topm)
    return [
        (names["magnitude"], names["random"]), (names["magnitude"], names["low_attribution"]),
        (names["signed"], names["random"]), (names["signed"], names["low_attribution"]),
    ]


def evaluate_user(model: SASRec, full_hist: List[int], seq_ids: List[int], target_item: int, device: str, seq_len: int, user_seed: int, random_repeats: int = RANDOM_REPEATS, topm: int = TOPM) -> Dict:
    names = condition_names(topm)
    ig = compute_ig(model, seq_ids, target_item, device, IG_STEPS)
    original = ig["real_score"]

    magnitude_top = top_m_positions(ig["magnitude"], seq_ids, topm)
    signed_top = top_m_positions(ig["signed"], seq_ids, topm)  # most-positive-first, same selection mechanism as magnitude
    low_top = low_attribution_positions(ig["magnitude"], seq_ids, magnitude_top, topm)

    conditions: Dict[str, List[int]] = {
        names["magnitude"]: magnitude_top,
        names["signed"]: signed_top,
        names["low_attribution"]: low_top,
    }

    out: Dict[str, Dict] = {"original_score": original, "n_real_items": len(full_hist), "topm": topm}

    for name, positions in conditions.items():
        del_s = deletion_score(model, full_hist, positions, seq_len, target_item, device)
        mask_s = masked_score(model, seq_ids, positions, target_item, device)
        out[name] = {
            "positions": positions,
            "deletion_score": del_s, "deletion_signed_delta": original - del_s, "deletion_abs_delta": abs(original - del_s),
            "masking_score": mask_s, "masking_signed_delta": original - mask_s, "masking_abs_delta": abs(original - mask_s),
        }

    # Random control: repeated draws from an isolated RNG stream, averaged
    # per user to reduce single-draw noise in what's meant to be a noise floor.
    rng = random.Random(user_seed)
    del_signed, del_abs, mask_signed, mask_abs = [], [], [], []
    repeats = []
    for _ in range(random_repeats):
        positions = random_positions(seq_ids, rng, topm)
        del_s = deletion_score(model, full_hist, positions, seq_len, target_item, device)
        mask_s = masked_score(model, seq_ids, positions, target_item, device)
        del_signed.append(original - del_s)
        del_abs.append(abs(original - del_s))
        mask_signed.append(original - mask_s)
        mask_abs.append(abs(original - mask_s))
        repeats.append({"positions": positions, "deletion_score": del_s, "masking_score": mask_s})
    out[names["random"]] = {
        "repeats": repeats,
        "deletion_signed_delta": float(np.mean(del_signed)), "deletion_abs_delta": float(np.mean(del_abs)),
        "masking_signed_delta": float(np.mean(mask_signed)), "masking_abs_delta": float(np.mean(mask_abs)),
    }

    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def bootstrap_mean_diff(values_a: List[float], values_b: List[float], n_bootstrap: int, seed: int) -> Dict:
    """Paired bootstrap over users for a mean-difference outcome (not a
    pooled ratio like Analysis A/Experiment 2 -- each user contributes
    exactly one number per condition here, so resampling users and taking
    the mean difference directly is the correct unit, no synthetic-key
    machinery needed)."""
    rng = random.Random(seed)
    n = len(values_a)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choices(range(n), k=n)
        a = sum(values_a[i] for i in idx) / n
        b = sum(values_b[i] for i in idx) / n
        diffs.append(a - b)
    s = sorted(diffs)
    return {
        "mean_diff": sum(values_a) / n - sum(values_b) / n,
        "ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5),
        "n_users": n,
    }


def aggregate(records: List[Dict], n_bootstrap: int, seed: int, topm: int) -> Dict:
    conditions = list(condition_names(topm).values())
    pairs = comparison_pairs(topm)
    result: Dict = {"n_users": len(records), "per_condition": {}, "comparisons": {}}

    for cond in conditions:
        for intervention in ("deletion", "masking"):
            for metric in ("signed_delta", "abs_delta"):
                key = f"{intervention}_{metric}"
                values = [r[cond][key] for r in records]
                result["per_condition"].setdefault(cond, {})[key] = {
                    "mean": float(np.mean(values)), "median": float(np.median(values)),
                    "std": float(np.std(values)), "min": float(np.min(values)), "max": float(np.max(values)),
                }

    for cond_a, cond_b in pairs:
        for intervention in ("deletion", "masking"):
            for metric in ("signed_delta", "abs_delta"):
                key = f"{intervention}_{metric}"
                values_a = [r[cond_a][key] for r in records]
                values_b = [r[cond_b][key] for r in records]
                result["comparisons"][f"{cond_a}_vs_{cond_b}_{key}"] = bootstrap_mean_diff(values_a, values_b, n_bootstrap, seed)

    return result


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def write_manifest(out_path: Path, config_path: str, random_repeats: int, topm: int, min_real_items: int) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": config_path, "ig_steps": IG_STEPS, "topm": topm, "random_repeats": random_repeats,
        "min_real_items_for_primary": min_real_items,
        "attribution_source_sha256": hashlib.sha256(Path("src/explain/attribution.py").read_bytes()).hexdigest(),
    }
    with open(out_path.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--user_ids_from", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--random_repeats", type=int, default=RANDOM_REPEATS)
    parser.add_argument("--topm", type=int, default=TOPM,
                         help="masking budget per condition. Default 3 reproduces the frozen primary analysis "
                              "exactly (same condition names, same min-history threshold of 2*topm=6). Pass "
                              "--topm 1 for the single-position sensitivity analysis (min-history threshold "
                              "becomes 2*1=2) -- use a DIFFERENT --output path so the frozen primary file is "
                              "never overwritten.")
    args = parser.parse_args()
    min_real_items = 2 * args.topm  # structural minimum for a disjoint top-m/low-m budget in every condition -- see TOPM's comment

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["model"]["seq_len"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], args.device)

    user_target_map = load_user_target_map(args.user_ids_from)
    user_ids = list(user_target_map.keys())
    print(f"Evaluating {len(user_ids)} users, {len(condition_names(args.topm))} conditions, "
          f"topm={args.topm}, random_repeats={args.random_repeats}, min_real_items_for_primary={min_real_items}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(out_path, args.config, args.random_repeats, args.topm, min_real_items)

    records = []
    with open(out_path, "w") as f:
        for i, uid in enumerate(user_ids):
            if uid not in train_seq or uid not in test_target:
                print(f"WARNING: {uid} not found in reconstructed sequences, skipping")
                continue
            full_hist = train_seq[uid][-seq_len:]
            seq_ids = pad_sequence(full_hist, seq_len)
            target_idx = test_target[uid]
            user_seed = RANDOM_SEED_BASE + i  # deterministic, isolated per-user random stream

            result = evaluate_user(model, full_hist, seq_ids, target_idx, args.device, seq_len, user_seed, args.random_repeats, args.topm)
            record = {"user_id": uid, "target_item_idx": target_idx, **result}
            f.write(json.dumps(record) + "\n")
            f.flush()
            records.append(record)

    print(f"Wrote {len(records)} user records to {out_path}")

    # Below min_real_items (2*topm), low_attribution's budget can silently
    # shrink below topm once the magnitude condition's positions are
    # excluded from the candidate pool, breaking "matched masking budgets"
    # across conditions. Every user's raw record is still written above
    # regardless; only the AGGREGATE comparison excludes short histories,
    # and the exclusion is reported, never silent.
    primary_records = [r for r in records if r["n_real_items"] >= min_real_items]
    n_excluded = len(records) - len(primary_records)
    if n_excluded:
        print(f"Excluding {n_excluded}/{len(records)} users with <{min_real_items} real items "
              f"from the primary aggregate comparison (matched-budget guarantee doesn't hold below this threshold).")

    agg = aggregate(primary_records, args.n_bootstrap, args.seed, args.topm)
    agg["n_users_total"] = len(records)
    agg["n_users_excluded_short_history"] = n_excluded
    agg["min_real_items_for_primary"] = min_real_items
    agg["topm"] = args.topm
    agg_path = out_path.with_suffix(".aggregate.json")
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Wrote aggregate comparison to {agg_path} ({agg['n_users']} users in primary analysis, "
          f"{n_excluded} excluded for short history)")

    print(f"\n=== Comparisons at topm={args.topm} (deletion, signed delta) ===")
    for cond_a, cond_b in comparison_pairs(args.topm):
        c = agg["comparisons"][f"{cond_a}_vs_{cond_b}_deletion_signed_delta"]
        print(f"  {cond_a} vs {cond_b}: mean_diff={c['mean_diff']:+.4f}  95% CI=[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]")
    print("\nReminder: a positive mean_diff on magnitude/signed conditions vs random/low_attribution supports IG "
          "identifying behaviourally important interactions. Do not assume signed_delta > 0 is required -- "
          "Experiment 1 found some magnitude-top3 picks have net-negative signed attribution, so removing them "
          "could legitimately decrease the score (negative delta), which would itself be informative, not an error.")


if __name__ == "__main__":
    main()
