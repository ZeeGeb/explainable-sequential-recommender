# file: src/eval/semantic/score_directional_audit.py
"""
Scores a COMPLETED directional_audit_BLIND.csv (see
build_directional_audit_sample.py) against the withheld
directional_audit_KEY.csv -- the comparison step that must never happen
before annotation is frozen (safeguard 1: this script, not the annotator,
is the only thing that ever reads both files at once).

Reports two failure modes SEPARATELY, not collapsed into one "wrong" bucket
(safeguard 3):
  - omission: item_reference=mentioned, expressed_direction=not_stated --
    the generator talks about the item but never makes an attribution-
    direction claim about it at all.
  - reversal: expressed_direction is a stated direction (supports/opposes)
    that disagrees with the hidden true_direction -- the generator DOES
    make a claim, and the claim is wrong.
  - overclaim: true_direction=unclear but expressed_direction is a
    confident supports/opposes -- claiming certainty the signed IG value
    doesn't support, a distinct failure from a clean reversal.
  - underclaim: true_direction is supports/opposes but expressed_direction
    is unclear -- hedging where a real signal existed. Milder than a
    reversal; reported separately rather than folded into "disagreement."

Reports every rate at BOTH the item level (518 rows) AND the explanation
level (166 clusters), with the explanation-level numbers given a paired
bootstrap CI that resamples EXPLANATIONS, not items (safeguard 2 -- the
518 item rows are not independent observations; naive item-level CIs
would overstate precision).

Usage:
    python -m src.eval.semantic.score_directional_audit \\
        --blind results/ig_audit/directional_audit_BLIND.csv \\
        --key results/ig_audit/directional_audit_KEY.csv \\
        --output results/ig_audit/directional_audit_scored.json \\
        --n_bootstrap 10000 --seed 20261103
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

N_BOOTSTRAP_DEFAULT = 10000
BOOTSTRAP_SEED_DEFAULT = 20261103
DIRECTIONS = {"supports", "opposes", "unclear"}


def _percentile(sorted_values: List[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    idx = (q / 100.0) * (n - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sorted_values[int(idx)]
    frac = idx - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def load_and_join(blind_path: str, key_path: str) -> List[Dict]:
    blind = {r["row_id"]: r for r in csv.DictReader(open(blind_path, encoding="utf-8"))}
    key = {r["row_id"]: r for r in csv.DictReader(open(key_path, encoding="utf-8"))}

    missing = set(blind) - set(key)
    if missing:
        raise SystemExit(f"{len(missing)} row(s) in --blind have no matching key entry -- "
                          f"wrong key file? First few: {sorted(missing)[:5]}")

    unannotated = [rid for rid, r in blind.items()
                   if not r.get("item_reference", "").strip()]
    if unannotated:
        print(f"WARNING: {len(unannotated)}/{len(blind)} rows have no item_reference annotation yet "
              f"-- excluded from scoring. First few: {unannotated[:5]}")

    joined = []
    for rid, b in blind.items():
        if not b.get("item_reference", "").strip():
            continue
        k = key[rid]
        variant, user_id, item_idx = rid.split("|")
        joined.append({
            "row_id": rid, "variant": variant, "user_id": user_id, "item_index": int(item_idx),
            "explanation_key": f"{variant}|{user_id}",
            "item_reference": b["item_reference"].strip(),
            "expressed_direction": b.get("expressed_direction", "").strip(),
            "true_direction": k["true_direction"].strip(),
        })
    return joined


def classify_outcome(item_reference: str, expressed: str, true_direction: str) -> str:
    if item_reference == "not_mentioned":
        return "not_mentioned"
    if item_reference == "ambiguous":
        return "ambiguous_reference"
    # item_reference == "mentioned" from here on
    if expressed == "not_stated":
        return "omission"
    if expressed == "ambiguous":
        return "ambiguous_expression"
    if expressed not in DIRECTIONS or true_direction not in DIRECTIONS:
        return "unscored"  # malformed/blank expressed_direction on a mentioned item
    if expressed == true_direction:
        return "exact_match"
    if true_direction == "unclear" and expressed in ("supports", "opposes"):
        return "overclaim"
    if expressed == "unclear" and true_direction in ("supports", "opposes"):
        return "underclaim"
    if {expressed, true_direction} == {"supports", "opposes"}:
        return "reversal"
    return "unscored"


def rate(rows: List[Dict], predicate) -> Optional[float]:
    if not rows:
        return None
    return sum(1 for r in rows if predicate(r)) / len(rows)


def item_level_summary(rows: List[Dict]) -> Dict:
    outcomes = [classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) for r in rows]
    from collections import Counter
    counts = Counter(outcomes)
    mentioned = [r for r, o in zip(rows, outcomes) if o not in ("not_mentioned", "ambiguous_reference")]
    return {
        "n_items": len(rows),
        "outcome_counts": dict(counts),
        "reference_rate": rate(rows, lambda r: True),  # placeholder; real breakdown below
        "item_reference_distribution": dict(Counter(r["item_reference"] for r in rows)),
        "n_mentioned": len(mentioned),
        "omission_rate_among_mentioned": rate(mentioned, lambda r: classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) == "omission"),
        "exact_match_rate_among_mentioned": rate(mentioned, lambda r: classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) == "exact_match"),
        "reversal_rate_among_mentioned": rate(mentioned, lambda r: classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) == "reversal"),
        "overclaim_rate_among_mentioned": rate(mentioned, lambda r: classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) == "overclaim"),
        "underclaim_rate_among_mentioned": rate(mentioned, lambda r: classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) == "underclaim"),
    }


def explanation_level_rates(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    """One row per explanation: does it contain >=1 item with each outcome
    (binary presence, not a count) -- this is the unit the bootstrap below
    resamples, so a 10-item explanation doesn't get 10x the weight of a
    1-item explanation in the CI."""
    by_expl: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_expl[r["explanation_key"]].append(r)

    out = {}
    for expl, expl_rows in by_expl.items():
        mentioned = [r for r in expl_rows if r["item_reference"] == "mentioned"]
        outcomes = [classify_outcome(r["item_reference"], r["expressed_direction"], r["true_direction"]) for r in mentioned]
        out[expl] = {
            "n_items": len(expl_rows), "n_mentioned": len(mentioned),
            "has_omission": any(o == "omission" for o in outcomes),
            "has_reversal": any(o == "reversal" for o in outcomes),
            "has_overclaim": any(o == "overclaim" for o in outcomes),
            "has_exact_match": any(o == "exact_match" for o in outcomes),
            "all_mentioned_omitted": bool(mentioned) and all(o == "omission" for o in outcomes),
        }
    return out


def bootstrap_explanation_rate(expl_rates: Dict[str, Dict], field: str, n_bootstrap: int, seed: int) -> Dict:
    rng = random.Random(seed)
    expl_keys = list(expl_rates.keys())
    vals = []
    for _ in range(n_bootstrap):
        draw = rng.choices(expl_keys, k=len(expl_keys))
        vals.append(sum(1 for e in draw if expl_rates[e][field]) / len(draw))
    s = sorted(vals)
    point = sum(1 for e in expl_keys if expl_rates[e][field]) / len(expl_keys)
    return {"point_estimate": point, "ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5), "n_explanations": len(expl_keys)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blind", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP_DEFAULT)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    args = parser.parse_args()

    rows = load_and_join(args.blind, args.key)
    print(f"{len(rows)} annotated rows scored.")

    results: Dict = {"n_item_rows": len(rows)}
    results["item_level"] = {}
    results["explanation_level"] = {}

    for variant_filter, label in ((None, "ALL (both conditions pooled)"),
                                   ("attribution_retrieval_v2_top10_directional", "D only"),
                                   ("attribution_retrieval_v2_directional", "B+direction only")):
        subset = rows if variant_filter is None else [r for r in rows if r["variant"] == variant_filter]
        if not subset:
            continue
        results["item_level"][label] = item_level_summary(subset)
        expl_rates = explanation_level_rates(subset)
        boot = {
            field: bootstrap_explanation_rate(expl_rates, field, args.n_bootstrap, args.seed)
            for field in ("has_omission", "has_reversal", "has_overclaim", "has_exact_match", "all_mentioned_omitted")
        }
        results["explanation_level"][label] = {"n_explanations": len(expl_rates), **boot}

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")

    for label in results["item_level"]:
        il = results["item_level"][label]
        el = results["explanation_level"][label]
        print(f"\n=== {label} ===")
        print(f"  item-level (n={il['n_items']} items, {il['n_mentioned']} mentioned): "
              f"omission={il['omission_rate_among_mentioned']}, exact_match={il['exact_match_rate_among_mentioned']}, "
              f"reversal={il['reversal_rate_among_mentioned']}, overclaim={il['overclaim_rate_among_mentioned']}, "
              f"underclaim={il['underclaim_rate_among_mentioned']}")
        print(f"  explanation-level (n={el['n_explanations']} explanations, clustered bootstrap CI):")
        for field in ("has_omission", "has_reversal", "has_overclaim", "has_exact_match"):
            b = el[field]
            print(f"    {field}: {b['point_estimate']:.3f}  95% CI=[{b['ci_low']:.3f}, {b['ci_high']:.3f}]")


if __name__ == "__main__":
    main()
