# file: src/eval/semantic/experiment4_paired_counterfactual.py
"""
Experiment 4, Question B / Step 4: paired counterfactual (behavioural
faithfulness) analysis over the 20 users where BOTH explanation arms
(retrieval_only_v2 / attribution_retrieval_v2) independently resolve to an
explicit, uniquely-identified historical interaction, per the full
independent human audit (experiment4_REVALIDATED_HUMAN_INDEPENDENT_AUDIT.csv).
Supersedes the earlier 3-case descriptive illustration (experiment4_case_study.py),
which this script reuses rather than duplicates.

IMPORTANT ASYMMETRY, reported explicitly rather than averaged away: 18 of
the 20 users have BOTH arms citing the SAME historical item (verified
directly from the audited CSV, not assumed). For those users, the original
score s_u(H_u) and the intervention score s_u(H_u \\ i) depend only on the
user and the cited item, never on which arm cited it -- so the
counterfactual effect is NECESSARILY identical across arms for those 18.
This is a structural fact, not an empirical finding, and this script
verifies it holds exactly (byte-identical scores) as an internal sanity
check. Only the 2 users whose arms cite DIFFERENT historical items can
provide genuine between-arm contrast on counterfactual effect size. Every
statistic below is reported BOTH pooled over all 20 AND restricted to the
2 different-item users, per the explicit instruction not to interpret the
same-item pairs' identical effects as evidence of equal behavioural
faithfulness.

Primary intervention: deletion-and-reconstruction (deletion_score).
Sensitivity: fixed-position masking (masked_score). Both reused unchanged
from counterfactual_masking.py. Sequence validation and per-case scoring
reuse run_case() unchanged from experiment4_case_study.py -- no new
intervention logic, no changes to the production IG selection method or
explanation generator.

Usage:
    python -m src.eval.semantic.experiment4_paired_counterfactual \\
        --audited_csv results/ig_audit/experiment4_REVALIDATED_HUMAN_INDEPENDENT_AUDIT.csv \\
        --config configs/beauty_dev.yaml \\
        --output results/ig_audit/experiment4_paired_counterfactual.json \\
        --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from typing import Dict, List, Tuple

import yaml

from src.data.sequence import build_user_sequences, build_vocab, load_sequences, temporal_split
from src.eval.ig_attribution_audit import load_model
from src.eval.semantic.experiment4_case_study import run_case
from src.eval.semantic.paired_statistical_comparison import _percentile

ITEM_LEVEL_CLASS = "explicit_unique_historical_reference"
ARM_A = "retrieval_only_v2"
ARM_B = "attribution_retrieval_v2"
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261019


def load_matched_users(audited_csv: str) -> List[Dict]:
    with open(audited_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    by_group: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in rows:
        by_group[(r["user_id"], r["arm"])].append(r)

    group_item: Dict[Tuple[str, str], str] = {}
    for (u, a), grp in by_group.items():
        items = sorted(set(
            r["explanation_historical_item_id"] for r in grp
            if r["explanation_reference_classification"] == ITEM_LEVEL_CLASS and r["explanation_historical_item_id"].strip()
        ))
        if len(items) > 1:
            raise SystemExit(f"User {u} arm {a} has {len(items)} distinct explicit_unique historical_item_ids "
                              f"({items}) -- ambiguous, needs manual resolution before this script can proceed.")
        if items:
            group_item[(u, a)] = items[0]

    users = sorted(set(u for (u, a) in group_item))
    matched = []
    for u in users:
        if (u, ARM_A) in group_item and (u, ARM_B) in group_item:
            ro_item, ar_item = group_item[(u, ARM_A)], group_item[(u, ARM_B)]
            matched.append({"user_id": u, "ro_item": ro_item, "ar_item": ar_item, "same_item": ro_item == ar_item})
    return matched


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs)


def paired_bootstrap_diff(pairs: List[Tuple[float, float]], n_bootstrap: int, seed: int) -> Dict:
    """pairs: list of (value_a, value_b) per user. Returns CI for mean(b-a),
    resampling users (not pairs independently) -- same user-level resampling
    discipline as every other paired analysis in this project."""
    import random
    rng = random.Random(seed)
    diffs_by_user = [b - a for a, b in pairs]
    n = len(diffs_by_user)
    boot = []
    for _ in range(n_bootstrap):
        draw = rng.choices(diffs_by_user, k=n)
        boot.append(mean(draw))
    s = sorted(boot)
    return {"ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5), "n_bootstrap": n_bootstrap}


def summarize_arm(deltas: List[float]) -> Dict:
    return {
        "n": len(deltas),
        "mean_signed_delta": mean(deltas),
        "mean_abs_delta": mean([abs(d) for d in deltas]),
        "frac_positive_signed": sum(1 for d in deltas if d > 0) / len(deltas),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audited_csv", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    matched = load_matched_users(args.audited_csv)
    n_same = sum(1 for m in matched if m["same_item"])
    n_diff = len(matched) - n_same
    print(f"Loaded {len(matched)} matched users ({n_same} same-item, {n_diff} different-item).")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["model"]["seq_len"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], args.device)

    # Score every UNIQUE (user, item) pair once -- 18 same-item users need
    # only 1 case each, the 2 different-item users need 2 each.
    unique_pairs = set()
    for m in matched:
        unique_pairs.add((m["user_id"], m["ro_item"]))
        unique_pairs.add((m["user_id"], m["ar_item"]))
    print(f"Scoring {len(unique_pairs)} unique (user, item) pairs...")

    case_results: Dict[Tuple[str, str], Dict] = {}
    for user_id, item_id in sorted(unique_pairs):
        synthetic_claim = {
            "claim_id": f"{user_id}|{item_id}|paired_cf", "user_id": user_id, "arm": "paired_counterfactual",
            "claim_text": "(synthetic -- paired counterfactual analysis)", "historical_item_id": item_id,
        }
        case_results[(user_id, item_id)] = run_case(synthetic_claim, model, item2idx, train_seq, test_target, seq_len, args.device)

    n_failed = sum(1 for r in case_results.values() if not r["validation_status"].startswith(("PASS",)))
    print(f"Sequence validation: {len(case_results) - n_failed}/{len(case_results)} unique (user,item) pairs passed "
          f"(i.e. the cited item genuinely occurs in the user's real SASRec input sequence).")
    if n_failed:
        print("FAILED cases (excluded from the paired analysis below):")
        for (u, i), r in case_results.items():
            if not r["validation_status"].startswith(("PASS",)):
                print(f"  user={u} item={i}: {r['validation_status']}")

    failed_users = set()
    for m in matched:
        ro_r = case_results[(m["user_id"], m["ro_item"])]
        ar_r = case_results[(m["user_id"], m["ar_item"])]
        if not (ro_r["validation_status"].startswith("PASS") and ar_r["validation_status"].startswith("PASS")):
            failed_users.add(m["user_id"])
    usable = [m for m in matched if m["user_id"] not in failed_users]
    print(f"{len(usable)}/{len(matched)} matched users usable after sequence validation.")

    # Sanity check: for same-item users, deletion/masking scores MUST be
    # byte-identical across arms (structural fact, not empirical) -- verify
    # this rather than assume it.
    for m in usable:
        if m["same_item"]:
            ro_r = case_results[(m["user_id"], m["ro_item"])]
            ar_r = case_results[(m["user_id"], m["ar_item"])]
            assert ro_r["deletion_score"] == ar_r["deletion_score"], \
                f"User {m['user_id']}: same cited item but different deletion scores across arms -- investigate."
            assert ro_r["masking_score"] == ar_r["masking_score"], \
                f"User {m['user_id']}: same cited item but different masking scores across arms -- investigate."

    def arm_deltas(users_subset: List[Dict], arm_key: str, intervention: str) -> List[float]:
        field = f"{intervention}_signed_delta"
        return [case_results[(m["user_id"], m[arm_key])][field] for m in users_subset]

    def paired_tuples(users_subset: List[Dict], intervention: str) -> List[Tuple[float, float]]:
        field = f"{intervention}_signed_delta"
        return [(case_results[(m["user_id"], m["ro_item"])][field],
                  case_results[(m["user_id"], m["ar_item"])][field]) for m in users_subset]

    result = {"n_matched_total": len(matched), "n_same_item": n_same, "n_different_item": n_diff,
              "n_usable_after_validation": len(usable),
              "n_sequence_validation_failed_pairs": n_failed}

    diff_users = [m for m in usable if not m["same_item"]]

    for intervention in ("deletion", "masking"):
        block = {}
        for label, subset in (("all_20_pooled", usable), ("different_item_only", diff_users)):
            if not subset:
                block[label] = {"note": "no users in this subset (after sequence-validation exclusions)"}
                continue
            ro_d = arm_deltas(subset, "ro_item", intervention)
            ar_d = arm_deltas(subset, "ar_item", intervention)
            pairs = paired_tuples(subset, intervention)
            diff_stats = {"mean_diff_ar_minus_ro": mean([b - a for a, b in pairs])}
            if label == "all_20_pooled":
                diff_stats["bootstrap_ci"] = paired_bootstrap_diff(pairs, N_BOOTSTRAP, BOOTSTRAP_SEED)
                diff_stats["caveat"] = (f"{sum(1 for m in subset if m['same_item'])}/{len(subset)} pairs are "
                                         f"STRUCTURALLY identical (same cited item in both arms) -- this CI is "
                                         f"diluted toward zero by construction, not by evidence of equal faithfulness.")
            else:
                diff_stats["note"] = "Descriptive only (n=2) -- no bootstrap CI implied or computed."
            block[label] = {
                ARM_A: summarize_arm(ro_d), ARM_B: summarize_arm(ar_d),
                "paired_diff": diff_stats,
            }
        result[intervention] = block

    result["per_user_detail"] = [
        {
            "user_id": m["user_id"], "same_item": m["same_item"],
            "ro_item": m["ro_item"], "ar_item": m["ar_item"],
            "ro_deletion_signed_delta": case_results[(m["user_id"], m["ro_item"])]["deletion_signed_delta"],
            "ar_deletion_signed_delta": case_results[(m["user_id"], m["ar_item"])]["deletion_signed_delta"],
            "ro_masking_signed_delta": case_results[(m["user_id"], m["ro_item"])]["masking_signed_delta"],
            "ar_masking_signed_delta": case_results[(m["user_id"], m["ar_item"])]["masking_signed_delta"],
        }
        for m in usable
    ]

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    for intervention in ("deletion", "masking"):
        print(f"\n-- {intervention} intervention --")
        for label in ("all_20_pooled", "different_item_only"):
            b = result[intervention][label]
            print(f"  [{label}]")
            if "note" in b:
                print(f"    {b['note']}")
                continue
            for arm in (ARM_A, ARM_B):
                s = b[arm]
                print(f"    {arm}: mean_signed={s['mean_signed_delta']:+.4f}  mean_abs={s['mean_abs_delta']:.4f}  "
                      f"frac_positive={s['frac_positive_signed']:.1%}  (n={s['n']})")
            pd = b["paired_diff"]
            ci = pd.get("bootstrap_ci")
            ci_str = f"  CI=[{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]" if ci else ""
            print(f"    paired diff (arm_b - arm_a): {pd['mean_diff_ar_minus_ro']:+.4f}{ci_str}")
            if "caveat" in pd:
                print(f"    CAVEAT: {pd['caveat']}")
            if "note" in pd:
                print(f"    {pd['note']}")

    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
