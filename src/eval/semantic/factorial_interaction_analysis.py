# file: src/eval/semantic/factorial_interaction_analysis.py
"""
Analysis A extension: the evidence-count x direction-awareness 2x2
(B/C/"B+direction"/D) as an actual factorial analysis, not just seven
pairwise contrasts. Answers three questions the pairwise comparisons in
paired_statistical_comparison.py cannot answer directly:

  - count_effect: the main effect of going from 3 to 10 items, AVERAGED
    across both direction conditions (no-direction and direction-aware).
  - direction_effect: the main effect of adding direction labels, AVERAGED
    across both item counts (3 and 10).
  - interaction_effect: whether direction-awareness's effect DEPENDS on
    item count -- (Y_D - Y_C) - (Y_"B+direction" - Y_B). This is exactly
    what the B-vs-C, C-vs-D, B-vs-"B+direction" pairwise results already
    hinted at (direction hurts significantly at 3 items, not at 10) but
    never formally tested as a single interaction estimate with its own CI.

ESTIMAND, stated explicitly: every Y below is the
POOLED metric (semantic_support_metrics/personalization_claim_metrics
applied to the pooled claims of a user resample), recomputed fresh on each
bootstrap resample -- the SAME estimand and resampling discipline used
everywhere else in this project (paired_statistical_comparison.py's
bootstrap_diff), NOT an average of per-user ratios. This matters especially
for UPR_pooled, where a difference-in-differences of pooled ratios is a
genuinely different quantity from an average of per-user differences -- the
latter is not computed here, by design, for consistency with every other
number already reported from this claims file.

Reuses load_claims_file, semantic_support_metrics, personalization_claim_metrics,
_percentile verbatim from the existing, already-verified modules -- no new
metric definitions.

Usage:
    python -m src.eval.semantic.factorial_interaction_analysis \\
        --claims results/semantic_eval/claims_rule7.jsonl \\
        --output results/semantic_eval/factorial_interaction_rule7.json \\
        --n_bootstrap 10000 --seed 20261019
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

from src.eval.semantic.metrics import semantic_support_metrics, personalization_claim_metrics
from src.eval.semantic.paired_statistical_comparison import load_claims_file, _percentile

GroupKey = Tuple[str, str, str]

ARM_B = ("gpt-4o-mini", "attribution_retrieval", "v2")
ARM_C = ("gpt-4o-mini", "attribution_retrieval_top10", "v2")
ARM_BDIR = ("gpt-4o-mini", "attribution_retrieval_directional", "v2")
ARM_D = ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2")

CELL_LABELS = {"B": ARM_B, "C": ARM_C, "B+direction": ARM_BDIR, "D": ARM_D}

N_BOOTSTRAP_DEFAULT = 10000
BOOTSTRAP_SEED_DEFAULT = 20261019
JUDGEMENT_KEY = "judgement_prompt"


def paired_users_all_four(status: Dict) -> List[str]:
    sets = [set(status.get(arm, {})) for arm in CELL_LABELS.values()]
    common = set.intersection(*sets) if sets else set()
    union = set.union(*sets) if sets else set()
    if common != union:
        missing = {
            label: sorted(union - set(status.get(arm, {})))
            for label, arm in CELL_LABELS.items()
        }
        print(f"WARNING: not all four cells share the exact same user population. "
              f"Users missing per cell: { {k: v for k, v in missing.items() if v} }")
    return sorted(common)


def pooled_g_prompt(claims_by_group: Dict, arm: GroupKey, users: List[str]) -> float:
    flat = [c[JUDGEMENT_KEY] for u in users for c in claims_by_group.get(arm, {}).get(u, [])]
    return semantic_support_metrics(flat)["G_semantic"]


def pooled_upr(claims_by_group: Dict, arm: GroupKey, users: List[str]) -> float:
    by_expl = {u: claims_by_group.get(arm, {}).get(u, []) for u in users if u in claims_by_group.get(arm, {})}
    return personalization_claim_metrics(by_expl, judgement_key=JUDGEMENT_KEY)["UPR_pooled"]


def effects_from_cells(y: Dict[str, float]) -> Dict[str, float]:
    """y: {"B":..,"C":..,"B+direction":..,"D":..} -> the three factorial effects."""
    return {
        "count_effect": ((y["C"] + y["D"]) / 2) - ((y["B"] + y["B+direction"]) / 2),
        "direction_effect": ((y["B+direction"] + y["D"]) / 2) - ((y["B"] + y["C"]) / 2),
        "interaction_effect": (y["D"] - y["C"]) - (y["B+direction"] - y["B"]),
    }


def point_estimates(claims_by_group: Dict, users: List[str], metric_fn) -> Dict[str, float]:
    y = {label: metric_fn(claims_by_group, arm, users) for label, arm in CELL_LABELS.items()}
    return {"cells": y, **effects_from_cells(y)}


def bootstrap_effects(claims_by_group: Dict, users: List[str], metric_fn,
                       n_bootstrap: int, seed: int) -> Dict[str, Dict]:
    rng = random.Random(seed)
    draws = {"count_effect": [], "direction_effect": [], "interaction_effect": []}
    n_undefined = 0
    for _ in range(n_bootstrap):
        draw = rng.choices(users, k=len(users))
        try:
            y = {label: metric_fn(claims_by_group, arm, draw) for label, arm in CELL_LABELS.items()}
            if any(v is None for v in y.values()):
                n_undefined += 1
                continue
            eff = effects_from_cells(y)
        except (ZeroDivisionError, TypeError):
            n_undefined += 1
            continue
        for k in draws:
            draws[k].append(eff[k])

    out = {}
    for k, vals in draws.items():
        if not vals:
            out[k] = {"ci_low": None, "ci_high": None, "n_valid_resamples": 0, "n_undefined_resamples": n_undefined}
            continue
        s = sorted(vals)
        out[k] = {
            "ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5),
            "n_valid_resamples": len(vals), "n_undefined_resamples": n_undefined, "n_bootstrap": n_bootstrap,
        }
    return out


def run_metric(name: str, metric_fn, claims_by_group: Dict, users: List[str], n_bootstrap: int, seed: int) -> Dict:
    point = point_estimates(claims_by_group, users, metric_fn)
    boot = bootstrap_effects(claims_by_group, users, metric_fn, n_bootstrap, seed)
    result = {"metric": name, "n_users": len(users), "cell_point_estimates": point["cells"]}
    for eff in ("count_effect", "direction_effect", "interaction_effect"):
        result[eff] = {"point_estimate": point[eff], **boot[eff]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP_DEFAULT)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    args = parser.parse_args()

    status, _target, claims_by_group = load_claims_file(args.claims)

    missing_cells = [label for label, arm in CELL_LABELS.items() if arm not in status]
    if missing_cells:
        raise SystemExit(f"Missing cell(s) in {args.claims}: {missing_cells}. "
                          f"All four of B/C/B+direction/D must be present to run this analysis.")

    users = paired_users_all_four(status)
    print(f"{len(users)} users present in all four cells.")

    results = {
        "estimand": "pooled metric per resample (same discipline as paired_statistical_comparison.py), "
                    "NOT average of per-user differences -- see module docstring",
        "cells": {label: f"{arm[0]}|{arm[1]}|{arm[2]}" for label, arm in CELL_LABELS.items()},
        "n_users": len(users),
        "G_prompt": run_metric("G_prompt", pooled_g_prompt, claims_by_group, users, args.n_bootstrap, args.seed),
        "UPR_pooled": run_metric("UPR_pooled", pooled_upr, claims_by_group, users, args.n_bootstrap, args.seed),
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {out_path}")

    for metric in ("G_prompt", "UPR_pooled"):
        r = results[metric]
        print(f"\n=== {metric} ===")
        print(f"  cell point estimates: {r['cell_point_estimates']}")
        for eff in ("count_effect", "direction_effect", "interaction_effect"):
            e = r[eff]
            ci = f"[{e['ci_low']:.4f}, {e['ci_high']:.4f}]" if e['ci_low'] is not None else "undefined"
            print(f"  {eff}: point={e['point_estimate']:+.4f}  95% CI={ci}  (n_valid={e['n_valid_resamples']})")


if __name__ == "__main__":
    main()
