# file: src/eval/semantic/experiment4_traceability_paired_test.py
"""
Experiment 4, Question A: does attribution-guided generation increase the
probability that an explanation identifies a specific historical
interaction, compared to retrieval_only -- tested as a genuine PAIRED
binary comparison over the full dev user set (100 users), not just the 20
users where BOTH arms happen to be traceable.

Per-user traceability is defined as: does this (user, arm) have at least
one explanation_reference_classification == explicit_unique_historical_reference
claim, using the fully independently human-audited labels in
experiment4_REVALIDATED_HUMAN_INDEPENDENT_AUDIT.csv (NOT the earlier
partially-automated REVALIDATED file). A user/arm combination absent from
the export (8 of the 100 users: 4 have zero recorded causal claims in
retrieval_only_v2, 4 in attribution_retrieval_v2) is treated as untraceable
(False) for that arm -- absence of any causal_connection claim in an arm's
explanation means there is nothing to resolve, which is a genuine zero on
this measure, not missing data.

Reuses mcnemar_coverage/bootstrap_paired_coverage_diff/exact_mcnemar_p
directly from ig_reference_alignment.py / paired_statistical_comparison.py
-- same statistical machinery as Analysis A and Experiment 2, no new
inferential logic.

Usage:
    python -m src.eval.semantic.experiment4_traceability_paired_test \\
        --audited_csv results/ig_audit/experiment4_REVALIDATED_HUMAN_INDEPENDENT_AUDIT.csv \\
        --output results/ig_audit/experiment4_traceability_paired_test.json
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from typing import Dict, List

from src.eval.semantic.ig_reference_alignment import (
    N_BOOTSTRAP, BOOTSTRAP_SEED, bootstrap_paired_coverage_diff, coverage_rate, mcnemar_coverage,
)

ARM_A = "retrieval_only_v2"
ARM_B = "attribution_retrieval_v2"
ITEM_LEVEL_CLASS = "explicit_unique_historical_reference"


def build_per_user(rows: List[Dict], arm: str) -> Dict[str, Dict]:
    by_user: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        if r["arm"] == arm:
            by_user[r["user_id"]].append(r)
    return {
        u: {"has_reference": any(c["explanation_reference_classification"] == ITEM_LEVEL_CLASS for c in claims)}
        for u, claims in by_user.items()
    }


def main() -> None:
    global ARM_A, ARM_B
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audited_csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm_a", default=ARM_A, help="Arm name treated as the baseline (default: retrieval_only_v2)")
    parser.add_argument("--arm_b", default=ARM_B, help="Arm name treated as the comparison (default: attribution_retrieval_v2)")
    args = parser.parse_args()
    ARM_A, ARM_B = args.arm_a, args.arm_b

    with open(args.audited_csv, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    all_users = sorted(set(r["user_id"] for r in rows))
    print(f"Full dev user universe: {len(all_users)} users.")

    per_user_a = build_per_user(rows, ARM_A)
    per_user_b = build_per_user(rows, ARM_B)

    n_missing_a = sum(1 for u in all_users if u not in per_user_a)
    n_missing_b = sum(1 for u in all_users if u not in per_user_b)
    print(f"{n_missing_a} user(s) have zero recorded causal claims in {ARM_A} (treated as untraceable).")
    print(f"{n_missing_b} user(s) have zero recorded causal claims in {ARM_B} (treated as untraceable).")

    coverage_fn = lambda u: bool(u.get("has_reference"))
    rate_a = coverage_rate(per_user_a, all_users, coverage_fn)
    rate_b = coverage_rate(per_user_b, all_users, coverage_fn)

    mcnemar = mcnemar_coverage(per_user_a, per_user_b, all_users, coverage_fn)
    boot = bootstrap_paired_coverage_diff(per_user_a, per_user_b, all_users, N_BOOTSTRAP, BOOTSTRAP_SEED, coverage_fn)

    result = {
        "n_users": len(all_users),
        "arm_a": ARM_A, "arm_b": ARM_B,
        "traceability_rate_arm_a": rate_a, "traceability_rate_arm_b": rate_b,
        "observed_diff_b_minus_a": rate_b - rate_a,
        "bootstrap_ci_diff_b_minus_a": {"ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                                         "n_bootstrap": boot["n_valid_resamples"]},
        "mcnemar": mcnemar,
        "n_missing_arm_a": n_missing_a, "n_missing_arm_b": n_missing_b,
    }

    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{ARM_A}: {rate_a:.3f}  ({sum(1 for u in all_users if coverage_fn(per_user_a.get(u, {})))}/{len(all_users)})")
    print(f"{ARM_B}: {rate_b:.3f}  ({sum(1 for u in all_users if coverage_fn(per_user_b.get(u, {})))}/{len(all_users)})")
    print(f"Observed difference ({ARM_B} - {ARM_A}): {rate_b - rate_a:+.3f}")
    print(f"Paired bootstrap 95% CI: [{boot['ci_low']:+.3f}, {boot['ci_high']:+.3f}]  (n={boot['n_valid_resamples']})")
    print(f"McNemar 2x2: both={mcnemar['both']}  neither={mcnemar['neither']}  "
          f"{ARM_A}_only={mcnemar['arm_a_only']}  {ARM_B}_only={mcnemar['arm_b_only']}")
    print(f"Exact McNemar p-value: {mcnemar['p_exact_mcnemar']:.6f}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
