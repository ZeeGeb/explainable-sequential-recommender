# file: src/eval/semantic/paired_statistical_comparison.py
"""
Analysis A: paired statistical comparison of semantic groundedness and
personalization metrics across (model, variant, version) groups, per the
frozen docs/semantic_eval_analysis_plan.md. Operates entirely on an already-
judged claims.jsonl (or claims_rule7.jsonl) -- no OpenAI calls, no changes to
the frozen judge/extraction pipeline.

PRIMARY comparison: gpt-4o-mini, attribution_retrieval v1 vs v2.
PRIMARY outcomes: G_prompt (semantic_support_metrics, judgement_prompt view)
and UPR_pooled (personalization_claim_metrics, judgement_prompt view).
Everything else (other generators' v1-vs-v2, retrieval_only-vs-
attribution_retrieval) is SECONDARY/exploratory -- reported with the same
machinery but excluded from the Holm family.

REUSES metrics.semantic_support_metrics and metrics.personalization_claim_metrics
verbatim for every point estimate AND every bootstrap resample. No metric is
redefined here.

Two function signatures matter for how resampling is implemented, and were
verified against metrics.py before writing the bootstrap loop:
  - semantic_support_metrics(judgements: List[str]) -> takes a FLAT list of
    judgement strings. Order and grouping don't matter to it.
  - personalization_claim_metrics(claims_by_explanation: Dict[str, List[Dict]],
    judgement_key=...) -> takes a dict keyed by explanation identity (here,
    user_id); n_total = len(claims_by_explanation), i.e. the metric's
    denominators come from the NUMBER OF DICT KEYS, not from len(claims).
    This has a direct bootstrap consequence: resampling a user WITH
    REPLACEMENT and re-keying duplicate draws under the same user_id would
    silently collapse them back to one dict entry and undercount the
    duplicate -- so every resampled draw gets a synthetic key
    f"{user_id}__{slot_index}", never the bare user_id, to guarantee
    len(claims_by_explanation) == the resample size exactly as a proper
    bootstrap requires.

A second, equally load-bearing subtlety: the CURRENT pipeline's UPR_pooled/
PCR/UER denominator (via aggregate_results.py's claims_by_explanation) only
ever contains users with status "ok" (i.e. the extractor returned >=1 claim,
of any type) -- a user with "ok_no_claims" or an error never gets a dict key
at all, so never enters that denominator. Reproducing the existing aggregate
values exactly (required below) means the bootstrap must preserve this: a
drawn user who is ok_no_claims/error in a given arm contributes NO
personalization-dict entry for that arm in that resample (not an
entry-with-empty-list, which would inflate n_total relative to what
aggregate_results.py currently reports). G_prompt pooling has no such
subtlety -- it only ever sees judgements that exist, so a missing user there
simply contributes nothing to the flat list.

PAIRING: the resampling population for a comparison is the user_ids present
in BOTH arms' explanation attempts (any status) -- validated to be a clean,
total match (no asymmetric set difference) before anything else runs, and
every paired user's target_item_id is checked for equality across arms, so
"paired by user_id" actually means "the same recommendation case," not just
"the same account." Both checks hard-fail the script if violated, rather
than silently proceeding on a sample that isn't actually matched.

Usage:
    python -m src.eval.semantic.paired_statistical_comparison \\
        --claims results/semantic_eval/claims_rule7.jsonl \\
        --reference_metrics results/semantic_eval/semantic_metrics_rule7.json \\
        --output results/semantic_eval/paired_statistical_comparison_rule7.json \\
        --n_bootstrap 10000 --seed 20261019

    # sensitivity analysis, original (pre-Rule-7) judge outputs
    python -m src.eval.semantic.paired_statistical_comparison \\
        --claims results/semantic_eval/claims.jsonl \\
        --reference_metrics results/semantic_eval/semantic_metrics_v1.json \\
        --output results/semantic_eval/paired_statistical_comparison_v1judge.json \\
        --n_bootstrap 10000 --seed 20261019
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.eval.semantic.metrics import (
    semantic_support_metrics,
    personalization_claim_metrics,
    explanation_validity_rate,
    PERSONALIZATION_CLAIM_TYPES,
)

GroupKey = Tuple[str, str, str]

N_BOOTSTRAP_DEFAULT = 10000
BOOTSTRAP_SEED_DEFAULT = 20261019
CI_PERCENTILES = (2.5, 97.5)
REPRODUCTION_TOLERANCE = 1e-6

PRIMARY_COMPARISON = {
    "label": "gpt-4o-mini attribution_retrieval v1 vs v2",
    "arm_a": ("gpt-4o-mini", "attribution_retrieval", "v1"),
    "arm_b": ("gpt-4o-mini", "attribution_retrieval", "v2"),
    "exploratory": False,
}

# "Same outcomes, same paired-bootstrap procedure" for the other two real
# generators -- same variant (attribution_retrieval) as the primary, model
# swapped, per docs/semantic_eval_analysis_plan.md's Secondary section.
SECONDARY_V1_VS_V2 = [
    {
        "label": "flan-t5-small attribution_retrieval v1 vs v2",
        "arm_a": ("flan-t5-small", "attribution_retrieval", "v1"),
        "arm_b": ("flan-t5-small", "attribution_retrieval", "v2"),
        "exploratory": True,
    },
    {
        "label": "flan-t5-base attribution_retrieval v1 vs v2",
        "arm_a": ("flan-t5-base", "attribution_retrieval", "v1"),
        "arm_b": ("flan-t5-base", "attribution_retrieval", "v2"),
        "exploratory": True,
    },
]

# retrieval_only vs. attribution_retrieval, same version, each real
# generator -- both versions included since RESULT_PATHS has both for all
# three real generators.
SECONDARY_RETRIEVAL_VS_ATTRIBUTION = [
    {
        "label": f"{model} retrieval_only vs attribution_retrieval ({version})",
        "arm_a": (model, "retrieval_only", version),
        "arm_b": (model, "attribution_retrieval", version),
        "exploratory": True,
    }
    for model in ("flan-t5-small", "flan-t5-base", "gpt-4o-mini")
    for version in ("v1", "v2")
]

# Condition C ablation: gpt-4o-mini attribution_retrieval v2 (topm=3, B) vs.
# attribution_retrieval_top10 v2 (topm=10, C) -- evidence-count-controlled
# follow-up, NOT pre-registered, so exploratory/unadjusted like every other
# secondary comparison here (see docs/semantic_eval_analysis_plan.md). Tests
# whether B's "no grounding difference vs. retrieval_only_v2" finding was an
# artifact of attribution_retrieval_v2 having 3x less evidence, not a real
# absence of effect.
SECONDARY_EVIDENCE_COUNT_ABLATION = [
    {
        "label": "gpt-4o-mini attribution_retrieval v2 (topm=3, B) vs attribution_retrieval_top10 v2 (topm=10, C)",
        "arm_a": ("gpt-4o-mini", "attribution_retrieval", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_top10", "v2"),
        "exploratory": True,
    },
    {
        "label": "gpt-4o-mini retrieval_only v2 vs attribution_retrieval_top10 v2 (evidence-count-matched)",
        "arm_a": ("gpt-4o-mini", "retrieval_only", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_top10", "v2"),
        "exploratory": True,
    },
    # Condition D: SAME item count and item identities as C -- isolates
    # "does communicating signed attribution direction change grounding",
    # holding evidence count/selection fixed. This is the comparison the
    # staged ablation plan calls out as the key test for D, decided before
    # inspecting C's results.
    {
        "label": "gpt-4o-mini attribution_retrieval_top10 v2 (C) vs attribution_retrieval_top10_directional v2 (D)",
        "arm_a": ("gpt-4o-mini", "attribution_retrieval_top10", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2"),
        "exploratory": True,
    },
    {
        "label": "gpt-4o-mini retrieval_only v2 vs attribution_retrieval_top10_directional v2 (evidence-count-matched + direction-aware)",
        "arm_a": ("gpt-4o-mini", "retrieval_only", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2"),
        "exploratory": True,
    },
    # Completes the 2x2 (evidence count x direction-aware) design. The four
    # cells are: B=(3,no-dir), C=(10,no-dir), this new condition=(3,dir),
    # D=(10,dir). B-vs-C and C-vs-D are already above; these three close the
    # remaining edges of the square.
    {
        "label": "gpt-4o-mini attribution_retrieval v2 (B, topm=3 no-direction) vs attribution_retrieval_directional v2 (topm=3, direction) -- isolates direction alone, count held at 3",
        "arm_a": ("gpt-4o-mini", "attribution_retrieval", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_directional", "v2"),
        "exploratory": True,
    },
    {
        "label": "gpt-4o-mini attribution_retrieval_directional v2 (topm=3, direction) vs attribution_retrieval_top10_directional v2 (D, topm=10, direction) -- isolates evidence count, direction held constant",
        "arm_a": ("gpt-4o-mini", "attribution_retrieval_directional", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2"),
        "exploratory": True,
    },
    {
        "label": "gpt-4o-mini retrieval_only v2 vs attribution_retrieval_directional v2 (topm=3, direction-aware only)",
        "arm_a": ("gpt-4o-mini", "retrieval_only", "v2"),
        "arm_b": ("gpt-4o-mini", "attribution_retrieval_directional", "v2"),
        "exploratory": True,
    },
]

SECONDARY_COMPARISONS = SECONDARY_V1_VS_V2 + SECONDARY_RETRIEVAL_VS_ATTRIBUTION + SECONDARY_EVIDENCE_COUNT_ABLATION

# Descriptive only (explanation_validity_rate + claim-type counts, no
# bootstrap/p-value) -- GPT-2's near-total rule-list-continuation failure
# mode leaves too few evaluable claims for a paired comparison to mean
# anything, per the frozen plan.
GPT2_DESCRIPTIVE_GROUPS = [
    ("gpt2", "retrieval_only", "v2"),
    ("gpt2", "attribution_retrieval", "v2"),
]

PRIMARY_FAMILY_METRICS = ["G_prompt", "UPR_pooled"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_claims_file(path: str):
    """Returns (status, target, claims_by_group):
      - status[group][user_id] = status string, from EVERY line (ok,
        ok_no_claims, error:...) -- the full set of attempted explanations.
      - target[group][user_id] = target_item_id, from every line (identical
        across a given explanation's lines by construction).
      - claims_by_group[group][user_id] = list of claim dicts (claim_type,
        judgement_record, judgement_prompt), built ONLY from status=="ok"
        lines -- matching aggregate_results.py's by_group exactly, which is
        what the existing aggregate G_prompt/UPR_pooled values were computed
        from. A user absent from this dict for a given group means that
        explanation was ok_no_claims or errored, same meaning as in
        aggregate_results.py.
    """
    status: Dict[GroupKey, Dict[str, str]] = defaultdict(dict)
    target: Dict[GroupKey, Dict[str, Optional[str]]] = defaultdict(dict)
    claims_by_group: Dict[GroupKey, Dict[str, List[Dict]]] = defaultdict(lambda: defaultdict(list))

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["model"], r["variant"], r["version"])
            status[key][r["user_id"]] = r["status"]
            target[key][r["user_id"]] = r.get("target_item_id")
            if r["status"] == "ok":
                claims_by_group[key][r["user_id"]].append({
                    "claim_type": r["claim_type"],
                    "judgement_record": r["judgement_record"],
                    "judgement_prompt": r["judgement_prompt"],
                })
    return status, target, claims_by_group


# ---------------------------------------------------------------------------
# Pairing validation
# ---------------------------------------------------------------------------

def paired_population(status: Dict, arm_a: GroupKey, arm_b: GroupKey) -> Tuple[List[str], List[str]]:
    """Returns (paired_users, unpaired_users). paired_users is every user_id
    with an attempted explanation (any status) in BOTH arms; unpaired_users
    is the symmetric-difference list that should, by design, be empty -- a
    non-empty result means the two arms were NOT run over the same dev-set
    population and the comparison is not safe to pair on user_id alone.
    """
    users_a = set(status.get(arm_a, {}))
    users_b = set(status.get(arm_b, {}))
    paired = sorted(users_a & users_b)
    unpaired = sorted(users_a ^ users_b)
    return paired, unpaired


def check_target_pairing(target: Dict, arm_a: GroupKey, arm_b: GroupKey, users: List[str]) -> List[Tuple[str, str, str]]:
    """Returns the list of (user_id, target_in_a, target_in_b) mismatches --
    matching user_id alone does not guarantee the same recommendation case
    was explained in both arms; this makes that assumption checked, not
    assumed.
    """
    mismatches = []
    for u in users:
        ta, tb = target[arm_a].get(u), target[arm_b].get(u)
        if ta is not None and tb is not None and ta != tb:
            mismatches.append((u, ta, tb))
    return mismatches


# ---------------------------------------------------------------------------
# Point estimates (also used as the zero-resample reproduction check)
# ---------------------------------------------------------------------------

def g_prompt_point(claims_by_group: Dict, arm: GroupKey, users: List[str], judgement_key: str) -> Optional[float]:
    flat = [c[judgement_key] for u in users for c in claims_by_group.get(arm, {}).get(u, [])]
    return semantic_support_metrics(flat)["G_semantic"]


def upr_pooled_point(claims_by_group: Dict, arm: GroupKey, users: List[str], judgement_key: str) -> Optional[float]:
    by_expl = {u: claims_by_group.get(arm, {}).get(u, []) for u in users if u in claims_by_group.get(arm, {})}
    return personalization_claim_metrics(by_expl, judgement_key=judgement_key)["UPR_pooled"]


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def _percentile(sorted_values: List[float], q: float) -> float:
    """Linear-interpolation percentile (same convention as numpy's default),
    implemented without a numpy dependency."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    idx = (q / 100.0) * (n - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sorted_values[int(idx)]
    frac = idx - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def bootstrap_diff(claims_by_group: Dict, arm_a: GroupKey, arm_b: GroupKey, paired_users: List[str],
                    n_bootstrap: int, seed: int, judgement_key: str = "judgement_prompt") -> Dict:
    """Paired bootstrap over users (with replacement), for BOTH primary
    outcomes in one pass (they share the same resampled user draws, so
    computing them together guarantees the pairing is identical for each).
    Returns raw diff lists plus undefined-resample counts -- CIs/p-values are
    computed by the caller so the raw diffs can also be inspected directly.
    """
    rng = random.Random(seed)
    diffs_g: List[float] = []
    diffs_upr: List[float] = []
    undefined_g = 0
    undefined_upr = 0

    group_a = claims_by_group.get(arm_a, {})
    group_b = claims_by_group.get(arm_b, {})

    for _ in range(n_bootstrap):
        draw = rng.choices(paired_users, k=len(paired_users))

        flat_a_g: List[str] = []
        flat_b_g: List[str] = []
        by_expl_a: Dict[str, List[Dict]] = {}
        by_expl_b: Dict[str, List[Dict]] = {}

        for slot, u in enumerate(draw):
            claims_a = group_a.get(u)
            claims_b = group_b.get(u)
            if claims_a is not None:
                flat_a_g.extend(c[judgement_key] for c in claims_a)
                by_expl_a[f"{u}__{slot}"] = claims_a  # synthetic key: see module docstring
            if claims_b is not None:
                flat_b_g.extend(c[judgement_key] for c in claims_b)
                by_expl_b[f"{u}__{slot}"] = claims_b

        g_a = semantic_support_metrics(flat_a_g)["G_semantic"]
        g_b = semantic_support_metrics(flat_b_g)["G_semantic"]
        if g_a is None or g_b is None:
            undefined_g += 1
        else:
            diffs_g.append(g_b - g_a)

        upr_a = personalization_claim_metrics(by_expl_a, judgement_key=judgement_key)["UPR_pooled"]
        upr_b = personalization_claim_metrics(by_expl_b, judgement_key=judgement_key)["UPR_pooled"]
        if upr_a is None or upr_b is None:
            undefined_upr += 1
        else:
            diffs_upr.append(upr_b - upr_a)

    return {
        "G_prompt": _summarize_diffs(diffs_g, undefined_g, n_bootstrap),
        "UPR_pooled": _summarize_diffs(diffs_upr, undefined_upr, n_bootstrap),
    }


def _summarize_diffs(diffs: List[float], n_undefined: int, n_bootstrap: int) -> Dict:
    if not diffs:
        return {"ci_low": None, "ci_high": None, "p_bootstrap_tail": None,
                "n_valid_resamples": 0, "n_undefined_resamples": n_undefined,
                "p_value_method": "percentile-tail bootstrap (undefined for all resamples)"}
    s = sorted(diffs)
    lo = _percentile(s, CI_PERCENTILES[0])
    hi = _percentile(s, CI_PERCENTILES[1])
    n = len(diffs)
    p_le = sum(1 for d in diffs if d <= 0) / n
    p_ge = sum(1 for d in diffs if d >= 0) / n
    p_tail = min(1.0, 2 * min(p_le, p_ge))
    return {
        "ci_low": lo, "ci_high": hi,
        "p_bootstrap_tail": p_tail,
        "p_value_method": "two-sided percentile-tail bootstrap p-value (2*min(P(diff<=0),P(diff>=0)) over valid resamples) "
                           "-- an empirical tail-area measure, NOT a calibrated null-hypothesis p-value. "
                           "The percentile CI is the primary inferential result; this p-value exists only to feed Holm correction.",
        "n_valid_resamples": n, "n_undefined_resamples": n_undefined, "n_bootstrap": n_bootstrap,
    }


# ---------------------------------------------------------------------------
# Holm correction
# ---------------------------------------------------------------------------

def holm_adjust(pvalues: List[float]) -> List[float]:
    """Standard Holm step-down adjusted p-values (same result as R's
    p.adjust(method="holm")). Returned in the SAME order as the input."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


# ---------------------------------------------------------------------------
# McNemar (UER supplement -- NOT part of the Holm family; tests P(>=1
# unsupported personalization claim), not UPR_pooled)
# ---------------------------------------------------------------------------

def _uer_flag(claims_by_group: Dict, arm: GroupKey, user: str, judgement_key: str) -> int:
    claims = claims_by_group.get(arm, {}).get(user)
    if claims is None:
        return 0
    return personalization_claim_metrics({user: claims}, judgement_key=judgement_key)["n_with_unsupported_personalization"]


def exact_mcnemar_p(b: int, c: int) -> float:
    """Exact (binomial) two-sided McNemar p-value on discordant pairs b, c --
    no scipy dependency. Matches scipy.stats.mcnemar(exact=True)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def mcnemar_uer(claims_by_group: Dict, arm_a: GroupKey, arm_b: GroupKey, paired_users: List[str],
                judgement_key: str = "judgement_prompt") -> Dict:
    both = neither = only_a = only_b = 0
    for u in paired_users:
        fa = _uer_flag(claims_by_group, arm_a, u, judgement_key)
        fb = _uer_flag(claims_by_group, arm_b, u, judgement_key)
        if fa and fb:
            both += 1
        elif fa and not fb:
            only_a += 1
        elif fb and not fa:
            only_b += 1
        else:
            neither += 1
    p = exact_mcnemar_p(b=only_b, c=only_a)
    return {
        "note": "Tests the paired difference in P(explanation has >=1 unsupported personalization claim). "
                "Does NOT directly test UPR_pooled (the pooled unsupported-claim RATE) -- reported as a "
                "supplementary binary-outcome check, outside the Holm family.",
        "both_flagged": both, "neither_flagged": neither,
        "arm_a_only_flagged": only_a, "arm_b_only_flagged": only_b,
        "arm_a_uer": (both + only_a) / len(paired_users) if paired_users else None,
        "arm_b_uer": (both + only_b) / len(paired_users) if paired_users else None,
        "p_exact_mcnemar": p,
    }


# ---------------------------------------------------------------------------
# Descriptive claim-type breakdown (both evidence views)
# ---------------------------------------------------------------------------

def claim_type_breakdown(claims_by_group: Dict, arm: GroupKey, users: List[str]) -> Dict:
    out = {}
    for view, key in (("record", "judgement_record"), ("prompt", "judgement_prompt")):
        counts: Dict[str, Counter] = defaultdict(Counter)
        for u in users:
            for c in claims_by_group.get(arm, {}).get(u, []):
                counts[c["claim_type"]][c[key]] += 1
        view_out = {}
        for ctype, ctr in counts.items():
            total = sum(ctr.values())
            view_out[ctype] = {
                "counts": dict(ctr),
                "total": total,
                "rates": {verdict: n / total for verdict, n in ctr.items()},
            }
        out[view] = view_out
    return out


# ---------------------------------------------------------------------------
# Reference-value reproduction check
# ---------------------------------------------------------------------------

def check_against_reference(reference: Optional[Dict], arm: GroupKey, g_prompt: Optional[float], upr_pooled: Optional[float]) -> Dict:
    if reference is None:
        return {"checked": False}
    key = f"{arm[0]}|{arm[1]}|{arm[2]}"
    ref_group = reference.get(key)
    if ref_group is None:
        return {"checked": False, "reason": f"group {key} not found in reference file"}
    ref_g = ref_group["prompt"]["G_semantic"]
    ref_upr = ref_group["prompt"]["UPR_pooled"]
    g_ok = (ref_g is None and g_prompt is None) or (ref_g is not None and g_prompt is not None and abs(ref_g - g_prompt) <= REPRODUCTION_TOLERANCE)
    upr_ok = (ref_upr is None and upr_pooled is None) or (ref_upr is not None and upr_pooled is not None and abs(ref_upr - upr_pooled) <= REPRODUCTION_TOLERANCE)
    return {
        "checked": True, "passed": bool(g_ok and upr_ok),
        "reference_G_prompt": ref_g, "computed_G_prompt": g_prompt,
        "reference_UPR_pooled": ref_upr, "computed_UPR_pooled": upr_pooled,
        "tolerance": REPRODUCTION_TOLERANCE,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_comparison(spec: Dict, status: Dict, target: Dict, claims_by_group: Dict,
                    reference: Optional[Dict], n_bootstrap: int, seed: int) -> Dict:
    arm_a, arm_b = spec["arm_a"], spec["arm_b"]
    paired_users, unpaired_users = paired_population(status, arm_a, arm_b)
    target_mismatches = check_target_pairing(target, arm_a, arm_b, paired_users)

    if unpaired_users:
        print(f"WARNING [{spec['label']}]: {len(unpaired_users)} users present in only one arm "
              f"-- pairing is NOT a clean match. First few: {unpaired_users[:5]}")
    if target_mismatches:
        print(f"WARNING [{spec['label']}]: {len(target_mismatches)} users have DIFFERENT target_item_id "
              f"between arms -- these are not matched recommendation cases. First few: {target_mismatches[:3]}")

    g_a = g_prompt_point(claims_by_group, arm_a, paired_users, "judgement_prompt")
    g_b = g_prompt_point(claims_by_group, arm_b, paired_users, "judgement_prompt")
    upr_a = upr_pooled_point(claims_by_group, arm_a, paired_users, "judgement_prompt")
    upr_b = upr_pooled_point(claims_by_group, arm_b, paired_users, "judgement_prompt")

    ref_check_a = check_against_reference(reference, arm_a, g_a, upr_a)
    ref_check_b = check_against_reference(reference, arm_b, g_b, upr_b)
    if ref_check_a.get("checked") and not ref_check_a.get("passed", True):
        raise SystemExit(f"REPRODUCTION CHECK FAILED for {arm_a}: {ref_check_a}")
    if ref_check_b.get("checked") and not ref_check_b.get("passed", True):
        raise SystemExit(f"REPRODUCTION CHECK FAILED for {arm_b}: {ref_check_b}")

    boot = bootstrap_diff(claims_by_group, arm_a, arm_b, paired_users, n_bootstrap, seed)
    mcnemar = mcnemar_uer(claims_by_group, arm_a, arm_b, paired_users)

    return {
        "label": spec["label"], "exploratory": spec["exploratory"],
        "arm_a": {"model": arm_a[0], "variant": arm_a[1], "version": arm_a[2]},
        "arm_b": {"model": arm_b[0], "variant": arm_b[1], "version": arm_b[2]},
        "n_paired_users": len(paired_users),
        "n_unpaired_users": len(unpaired_users),
        "n_target_item_mismatches": len(target_mismatches),
        "target_item_mismatches_sample": target_mismatches[:10],
        "reference_check": {"arm_a": ref_check_a, "arm_b": ref_check_b},
        "G_prompt": {"arm_a": g_a, "arm_b": g_b, "diff": (g_b - g_a) if (g_a is not None and g_b is not None) else None, **boot["G_prompt"]},
        "UPR_pooled": {"arm_a": upr_a, "arm_b": upr_b, "diff": (upr_b - upr_a) if (upr_a is not None and upr_b is not None) else None, **boot["UPR_pooled"]},
        "UER_mcnemar": mcnemar,
        "claim_type_breakdown": {
            "arm_a": claim_type_breakdown(claims_by_group, arm_a, paired_users),
            "arm_b": claim_type_breakdown(claims_by_group, arm_b, paired_users),
        },
    }


def apply_holm_to_primary(primary_result: Dict) -> None:
    """Holm correction across exactly the 2 primary-family tests, in place."""
    pvals = [primary_result[m]["p_bootstrap_tail"] for m in PRIMARY_FAMILY_METRICS]
    if any(p is None for p in pvals):
        for m in PRIMARY_FAMILY_METRICS:
            primary_result[m]["p_holm_adjusted"] = None
        return
    adjusted = holm_adjust(pvals)
    for m, p_adj in zip(PRIMARY_FAMILY_METRICS, adjusted):
        primary_result[m]["p_holm_adjusted"] = p_adj


def gpt2_descriptive(status: Dict, claims_by_group: Dict) -> Dict:
    out = {}
    for group in GPT2_DESCRIPTIVE_GROUPS:
        if group not in status:
            continue
        users = list(status[group])
        claims_by_expl = {u: claims_by_group.get(group, {}).get(u, []) for u in users if u in claims_by_group.get(group, {})}
        n_total_attempted = len(users)
        validity = explanation_validity_rate(claims_by_expl, n_total_attempted)
        claim_type_counts = Counter(c["claim_type"] for claims in claims_by_expl.values() for c in claims)
        out[f"{group[0]}|{group[1]}|{group[2]}"] = {
            "explanation_validity": validity,
            "claim_type_counts": dict(claim_type_counts),
            "note": "descriptive only -- not a paired statistical comparison, per the frozen analysis plan",
        }
    return out


def write_csv(all_results: List[Dict], path: str) -> None:
    fieldnames = ["comparison", "metric", "arm_a_value", "arm_b_value", "difference",
                  "ci_low", "ci_high", "p_value", "p_value_method", "p_holm_adjusted",
                  "family", "exploratory", "n_paired_users", "n_valid_resamples"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            family = "primary" if not r["exploratory"] else "secondary (exploratory, unadjusted)"
            for metric in ("G_prompt", "UPR_pooled"):
                m = r[metric]
                writer.writerow({
                    "comparison": r["label"], "metric": metric,
                    "arm_a_value": m["arm_a"], "arm_b_value": m["arm_b"], "difference": m["diff"],
                    "ci_low": m["ci_low"], "ci_high": m["ci_high"],
                    "p_value": m["p_bootstrap_tail"], "p_value_method": "percentile-tail bootstrap",
                    "p_holm_adjusted": m.get("p_holm_adjusted"),
                    "family": family, "exploratory": r["exploratory"],
                    "n_paired_users": r["n_paired_users"], "n_valid_resamples": m["n_valid_resamples"],
                })
            uer = r["UER_mcnemar"]
            writer.writerow({
                "comparison": r["label"], "metric": "UER (P(>=1 unsupported personalization claim))",
                "arm_a_value": uer["arm_a_uer"], "arm_b_value": uer["arm_b_uer"],
                "difference": (uer["arm_b_uer"] - uer["arm_a_uer"]) if (uer["arm_a_uer"] is not None and uer["arm_b_uer"] is not None) else None,
                "ci_low": "", "ci_high": "",
                "p_value": uer["p_exact_mcnemar"], "p_value_method": "exact McNemar (binomial on discordant pairs)",
                "p_holm_adjusted": "", "family": "supplementary (not in Holm family)",
                "exploratory": r["exploratory"], "n_paired_users": r["n_paired_users"], "n_valid_resamples": "",
            })


def write_manifest(out_path: Path, claims_path: str, n_bootstrap: int, seed: int) -> None:
    with open(claims_path, "rb") as f:
        claims_hash = hashlib.sha256(f.read()).hexdigest()
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_claims_file": claims_path, "source_claims_sha256": claims_hash,
        "n_bootstrap": n_bootstrap, "bootstrap_seed": seed,
        "ci": f"{CI_PERCENTILES[0]}/{CI_PERCENTILES[1]} percentile",
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote manifest to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--reference_metrics", default=None,
                         help="aggregate_results.py output (e.g. semantic_metrics_rule7.json) -- if given, "
                              "point estimates are asserted to match it within tolerance before any bootstrap runs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP_DEFAULT)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED_DEFAULT)
    args = parser.parse_args()

    status, target, claims_by_group = load_claims_file(args.claims)

    reference = None
    if args.reference_metrics:
        with open(args.reference_metrics) as f:
            reference = json.load(f)

    all_results = []

    print(f"Running PRIMARY comparison: {PRIMARY_COMPARISON['label']}")
    primary_result = run_comparison(PRIMARY_COMPARISON, status, target, claims_by_group, reference, args.n_bootstrap, args.seed)
    apply_holm_to_primary(primary_result)
    all_results.append(primary_result)

    for spec in SECONDARY_COMPARISONS:
        if spec["arm_a"] not in status or spec["arm_b"] not in status:
            print(f"SKIP (group not present in {args.claims}): {spec['label']}")
            continue
        print(f"Running secondary comparison: {spec['label']}")
        result = run_comparison(spec, status, target, claims_by_group, reference, args.n_bootstrap, args.seed)
        for m in PRIMARY_FAMILY_METRICS:
            result[m]["p_holm_adjusted"] = None  # explicitly not in the Holm family
        all_results.append(result)

    gpt2_block = gpt2_descriptive(status, claims_by_group)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"comparisons": all_results, "gpt2_descriptive": gpt2_block}, f, indent=2)
    print(f"Wrote {out_path}")

    csv_path = out_path.with_suffix(".csv")
    write_csv(all_results, str(csv_path))
    print(f"Wrote {csv_path}")

    write_manifest(out_path, args.claims, args.n_bootstrap, args.seed)

    p = primary_result
    print("\n=== PRIMARY RESULT ===")
    print(f"{PRIMARY_COMPARISON['label']} (n={p['n_paired_users']} paired users, "
          f"{p['n_unpaired_users']} unpaired, {p['n_target_item_mismatches']} target mismatches)")
    for m in PRIMARY_FAMILY_METRICS:
        r = p[m]
        print(f"  {m}: {r['arm_a']:.3f} -> {r['arm_b']:.3f}  diff={r['diff']:+.3f}  "
              f"95% CI=[{r['ci_low']:.3f}, {r['ci_high']:.3f}]  "
              f"p_raw={r['p_bootstrap_tail']:.4f}  p_holm={r['p_holm_adjusted']:.4f}")
    u = p["UER_mcnemar"]
    print(f"  UER (supplementary, exact McNemar): {u['arm_a_uer']:.3f} -> {u['arm_b_uer']:.3f}  "
          f"p_exact_mcnemar={u['p_exact_mcnemar']:.4f}")


if __name__ == "__main__":
    main()
