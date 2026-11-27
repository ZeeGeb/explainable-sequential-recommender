# file: src/eval/semantic/experiment4_ablation_paired_counterfactual.py
"""
Experiment 4 ablation: N-way paired counterfactual (behavioural faithfulness)
and IG-sign-agreement analysis over the evidence-selection/direction ablation
arms (C = attribution_retrieval_top10_v2, D =
attribution_retrieval_top10_directional_v2, "B+direction" =
attribution_retrieval_directional_v2), generalizing
experiment4_paired_counterfactual.py's design -- same deletion_score/
masked_score reuse from counterfactual_masking.py, same run_case() reuse from
experiment4_case_study.py, same user-level bootstrap discipline -- from a
single hardcoded arm pair to an arbitrary list of arms, compared pairwise.
Nothing in either reused module is modified.

Differs from experiment4_paired_counterfactual.py in one other respect: the
input CSV is the ablation's CLAIM-level validated output
(human_classification/historical_item_id per claim_id, written by
experiment4_reference_validation.py's `validate` subcommand), not an
explanation-level audit file with a dedicated
explanation_reference_classification/explanation_historical_item_id schema --
no such file exists for the ablation arms. The "cited item per (user, arm)"
is therefore derived here the same way the traceability re-aggregation
already did: group claims by (user_id, arm), take the set of
historical_item_id values among that group's explicit_unique_historical_reference
rows, and treat the (user, arm) as a valid citation ONLY if that set has
exactly one element (more than one -> ambiguous, excluded and reported, never
silently resolved -- same discipline as the original script's
load_matched_users()).

Adds one quantity the original script does not compute: IG sign agreement.
For every scored (user, item) pair that passes sequence validation, this also
calls compute_ig() (src/eval/ig_attribution_audit.py, unmodified) at the
production step count (ig_steps=32, see every config in this project) at the
SAME padded sequence position the counterfactual step used, and records
whether sign(deletion_signed_delta) and sign(masking_signed_delta) agree with
sign(IG's signed attribution at that position). A mismatch is NOT
automatically evidence IG is wrong -- deleting/masking a position changes the
sequence a causal-attention model sees, which can introduce distributional
effects a single-forward-pass local attribution does not capture -- so this
is reported as a descriptive agreement RATE, not a correctness verdict on
either method.

Usage:
    python -m src.eval.semantic.experiment4_ablation_paired_counterfactual \\
        --validated_csv results/ig_audit/experiment4_validated_references_ablation_v1.csv \\
        --arms attribution_retrieval_top10_v2,attribution_retrieval_top10_directional_v2,attribution_retrieval_directional_v2 \\
        --config configs/beauty_dev_openai_v2.yaml \\
        --output results/ig_audit/experiment4_ablation_paired_counterfactual.json \\
        --device cpu
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from typing import Dict, List, Tuple

import yaml

from src.data.sequence import build_user_sequences, build_vocab, load_sequences, pad_sequence, temporal_split
from src.eval.ig_attribution_audit import compute_ig, load_model
from src.eval.semantic.experiment4_case_study import run_case
from src.eval.semantic.paired_statistical_comparison import _percentile

ITEM_LEVEL_CLASS = "explicit_unique_historical_reference"
IG_STEPS = 32  # production step count -- every config in this project uses this unvaried (see ig_attribution_audit.py)
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261019


def load_cited_items(validated_csv: str) -> Dict[Tuple[str, str], str]:
    """Derives one historical_item_id per (user_id, arm) from the ablation's
    claim-level validated output. Ambiguous groups (more than one distinct
    cited item across that user/arm's claims) are reported and excluded,
    never silently resolved -- same discipline as
    experiment4_paired_counterfactual.py's load_matched_users().
    """
    with open(validated_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    by_group: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in rows:
        by_group[(r["user_id"], r["arm"])].append(r)

    cited: Dict[Tuple[str, str], str] = {}
    ambiguous = []
    for (u, a), grp in by_group.items():
        items = sorted(set(
            r["historical_item_id"] for r in grp
            if r.get("human_classification") == ITEM_LEVEL_CLASS and (r.get("historical_item_id") or "").strip()
        ))
        if len(items) > 1:
            ambiguous.append((u, a, items))
            continue
        if items:
            cited[(u, a)] = items[0]

    if ambiguous:
        print(f"WARNING: {len(ambiguous)} (user, arm) group(s) cite more than one distinct historical_item_id "
              f"across their claims -- excluded from this analysis, not silently resolved:")
        for u, a, items in ambiguous:
            print(f"  user={u} arm={a}: {items}")

    return cited


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)


def paired_bootstrap_diff(pairs: List[Tuple[float, float]], n_bootstrap: int, seed: int) -> Dict:
    """pairs: list of (value_a, value_b) per user. Returns CI for mean(b-a),
    resampling users (not pairs independently) -- same user-level resampling
    discipline as every other paired analysis in this project."""
    import random
    rng = random.Random(seed)
    diffs = [b - a for a, b in pairs]
    n = len(diffs)
    boot = [mean(rng.choices(diffs, k=n)) for _ in range(n_bootstrap)]
    s = sorted(boot)
    return {"ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5), "n_bootstrap": n_bootstrap}


def summarize_arm(deltas: List[float]) -> Dict:
    return {
        "n": len(deltas),
        "mean_signed_delta": mean(deltas),
        "mean_abs_delta": mean([abs(d) for d in deltas]),
        "frac_positive_signed": sum(1 for d in deltas if d > 0) / len(deltas),
    }


def sign_agree(a: float, b: float) -> bool:
    """True if a and b have the same sign. An exact 0 only agrees with
    another exact 0 -- avoids silently picking a side for a genuinely null
    effect."""
    if a == 0 or b == 0:
        return a == b
    return (a > 0) == (b > 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validated_csv", required=True)
    parser.add_argument("--arms", required=True, help="comma-separated arm names, as they appear in the 'arm' column")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",")]
    if len(arms) < 2:
        raise SystemExit("--arms must list at least 2 arms to compare pairwise")

    cited = load_cited_items(args.validated_csv)
    print(f"Loaded cited items for {len(cited)} (user, arm) groups across {len(arms)} requested arms.")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["model"]["seq_len"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], args.device)

    # Score every UNIQUE (user, item) pair across ALL requested arms once.
    unique_pairs = sorted(set((u, item) for (u, a), item in cited.items() if a in arms))
    print(f"Scoring {len(unique_pairs)} unique (user, item) pairs across all requested arms...")

    case_results: Dict[Tuple[str, str], Dict] = {}
    for user_id, item_id in unique_pairs:
        synthetic_claim = {
            "claim_id": f"{user_id}|{item_id}|ablation_paired_cf", "user_id": user_id,
            "arm": "ablation_paired_counterfactual",
            "claim_text": "(synthetic -- ablation paired counterfactual analysis)",
            "historical_item_id": item_id,
        }
        r = run_case(synthetic_claim, model, item2idx, train_seq, test_target, seq_len, args.device)

        # IG sign-agreement add-on: only computable for cases that passed
        # sequence validation (same real position used for deletion/masking).
        if r["validation_status"].startswith("PASS"):
            full_hist = train_seq[user_id][-seq_len:]
            seq_ids = pad_sequence(full_hist, seq_len)
            offset = seq_len - len(full_hist)
            padded_position = offset + r["chosen_real_index"]
            target_idx = test_target[user_id]
            ig_result = compute_ig(model, seq_ids, target_idx, args.device, IG_STEPS)
            ig_signed_at_position = ig_result["signed"][padded_position]
            r["ig_signed_at_cited_position"] = ig_signed_at_position
            r["ig_steps"] = IG_STEPS
            r["deletion_agrees_with_ig_sign"] = sign_agree(r["deletion_signed_delta"], ig_signed_at_position)
            r["masking_agrees_with_ig_sign"] = sign_agree(r["masking_signed_delta"], ig_signed_at_position)

        case_results[(user_id, item_id)] = r

    n_failed = sum(1 for r in case_results.values() if not r["validation_status"].startswith("PASS"))
    print(f"Sequence validation: {len(case_results) - n_failed}/{len(case_results)} unique (user,item) pairs passed.")
    if n_failed:
        print("FAILED cases (excluded from all pairwise analyses below):")
        for (u, i), r in case_results.items():
            if not r["validation_status"].startswith("PASS"):
                print(f"  user={u} item={i}: {r['validation_status']}")

    result = {
        "arms": arms, "n_unique_user_item_pairs_scored": len(unique_pairs),
        "n_sequence_validation_failed_pairs": n_failed, "pairwise": {},
    }

    # ---- pairwise comparisons ----
    for arm_a, arm_b in itertools.combinations(arms, 2):
        matched_users = sorted(
            u for u in {u for (u, a) in cited if a in (arm_a, arm_b)}
            if (u, arm_a) in cited and (u, arm_b) in cited
        )
        usable = []
        for u in matched_users:
            item_a, item_b = cited[(u, arm_a)], cited[(u, arm_b)]
            ra, rb = case_results[(u, item_a)], case_results[(u, item_b)]
            if ra["validation_status"].startswith("PASS") and rb["validation_status"].startswith("PASS"):
                usable.append({"user_id": u, "item_a": item_a, "item_b": item_b, "same_item": item_a == item_b})

        n_same = sum(1 for m in usable if m["same_item"])
        pair_key = f"{arm_a}__vs__{arm_b}"
        print(f"\n{pair_key}: {len(matched_users)} matched users, {len(usable)} usable after validation "
              f"({n_same} same-item, {len(usable) - n_same} different-item).")

        pair_block = {
            "arm_a": arm_a, "arm_b": arm_b, "n_matched": len(matched_users), "n_usable": len(usable),
            "n_same_item": n_same, "n_different_item": len(usable) - n_same,
        }

        for intervention in ("deletion", "masking"):
            field = f"{intervention}_signed_delta"
            deltas_a = [case_results[(m["user_id"], m["item_a"])][field] for m in usable]
            deltas_b = [case_results[(m["user_id"], m["item_b"])][field] for m in usable]
            pairs = list(zip(deltas_a, deltas_b))

            block = {"arm_a_summary": summarize_arm(deltas_a) if deltas_a else None,
                     "arm_b_summary": summarize_arm(deltas_b) if deltas_b else None}
            if pairs:
                block["paired_diff"] = {"mean_diff_b_minus_a": mean([b - a for a, b in pairs])}
                block["paired_diff"]["bootstrap_ci"] = paired_bootstrap_diff(pairs, N_BOOTSTRAP, BOOTSTRAP_SEED)
                if n_same:
                    block["paired_diff"]["caveat"] = (
                        f"{n_same}/{len(usable)} pairs are STRUCTURALLY identical (same cited item in both arms) -- "
                        f"this difference is diluted toward zero by construction for those pairs, not by evidence "
                        f"of equal faithfulness.")
            else:
                block["paired_diff"] = {"note": "no usable paired users"}
            pair_block[intervention] = block

        ig_cases = [case_results[(m["user_id"], m["item_a"])] for m in usable
                    if "ig_signed_at_cited_position" in case_results[(m["user_id"], m["item_a"])]]
        ig_cases += [case_results[(m["user_id"], m["item_b"])] for m in usable
                     if "ig_signed_at_cited_position" in case_results[(m["user_id"], m["item_b"])]]
        if ig_cases:
            pair_block["ig_sign_agreement"] = {
                "n": len(ig_cases),
                "deletion_agreement_rate": mean([1.0 if c["deletion_agrees_with_ig_sign"] else 0.0 for c in ig_cases]),
                "masking_agreement_rate": mean([1.0 if c["masking_agrees_with_ig_sign"] else 0.0 for c in ig_cases]),
            }

        pair_block["per_user_detail"] = [
            {
                "user_id": m["user_id"], "same_item": m["same_item"],
                f"{arm_a}_item": m["item_a"], f"{arm_b}_item": m["item_b"],
                f"{arm_a}_deletion_signed_delta": case_results[(m["user_id"], m["item_a"])]["deletion_signed_delta"],
                f"{arm_b}_deletion_signed_delta": case_results[(m["user_id"], m["item_b"])]["deletion_signed_delta"],
                f"{arm_a}_masking_signed_delta": case_results[(m["user_id"], m["item_a"])]["masking_signed_delta"],
                f"{arm_b}_masking_signed_delta": case_results[(m["user_id"], m["item_b"])]["masking_signed_delta"],
            }
            for m in usable
        ]

        result["pairwise"][pair_key] = pair_block

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    for pair_key, block in result["pairwise"].items():
        print(f"\n-- {pair_key} --  (n_usable={block['n_usable']}, {block['n_same_item']} same-item, "
              f"{block['n_different_item']} different-item)")
        for intervention in ("deletion", "masking"):
            b = block[intervention]
            pd = b["paired_diff"]
            if "note" in pd:
                print(f"  [{intervention}] {pd['note']}")
                continue
            a_s, b_s = b["arm_a_summary"], b["arm_b_summary"]
            ci = pd.get("bootstrap_ci")
            ci_str = f"  CI=[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]" if ci else ""
            print(f"  [{intervention}] {block['arm_a']}: mean_signed={a_s['mean_signed_delta']:+.4f} "
                  f"mean_abs={a_s['mean_abs_delta']:.4f}  |  {block['arm_b']}: "
                  f"mean_signed={b_s['mean_signed_delta']:+.4f} mean_abs={b_s['mean_abs_delta']:.4f}")
            print(f"    paired diff (b - a): {pd['mean_diff_b_minus_a']:+.4f}{ci_str}")
            if "caveat" in pd:
                print(f"    CAVEAT: {pd['caveat']}")
        if "ig_sign_agreement" in block:
            ig = block["ig_sign_agreement"]
            print(f"  [IG sign agreement] n={ig['n']}  deletion={ig['deletion_agreement_rate']:.1%}  "
                  f"masking={ig['masking_agreement_rate']:.1%}")

    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
