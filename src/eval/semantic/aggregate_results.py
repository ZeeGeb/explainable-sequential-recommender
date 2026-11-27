# file: src/eval/semantic/aggregate_results.py
"""
Aggregates run_claim_evaluation.py's raw per-claim JSONL into final metrics,
computed TWICE per group -- once against the user's true underlying records
(G_record_semantic etc.) and once against only what was actually shown in
the prompt (G_prompt_semantic etc.) -- since conflating them would hide the
central v1-vs-v2 finding (a claim can be factually true while being
ungrounded in what v1's prompt actually supplied). Also reports claim-type
breakdown, the IG-reference-alignment rate (NOT a faithfulness measure, see
entailment_judge.py), explanation_validity_rate (did the output even
attempt a user-connected recommendation reason, not just a product
description or an empty/failed one -- see metrics.py), and the frequency of
each explanation-level outcome (ok / ok_no_claims / error) so failures are
visible rather than silently dropped from the denominator.

Usage:
    python -m src.eval.semantic.aggregate_results \\
        --claims results/semantic_eval/claims.jsonl \\
        --output results/semantic_eval/semantic_metrics.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Dict, List

from src.eval.semantic.metrics import semantic_support_metrics, personalization_claim_metrics, uer_all, explanation_validity_rate


def load_lines(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate(lines: List[Dict]) -> Dict:
    by_group = defaultdict(list)

    # status is tracked PER EXPLANATION (model, variant, version, user_id),
    # not per line -- an "ok" explanation with N extracted claims writes N
    # JSONL lines all carrying status "ok", so counting status_by_group
    # directly off `lines` would count that one explanation N times and
    # inflate every denominator that uses it (including
    # explanation_validity_rate below). A dict keyed by explanation
    # identity collapses repeated lines from the same explanation to one
    # entry; status is identical across all of an explanation's lines so
    # last-write-wins is safe.
    explanation_status: Dict = {}
    for r in lines:
        key = (r["model"], r["variant"], r["version"])
        explanation_status[(key, r["user_id"])] = r["status"]
        if r["status"] == "ok":
            by_group[key].append(r)

    status_by_group = defaultdict(Counter)
    for (key, _user_id), status in explanation_status.items():
        status_by_group[key][status] += 1

    result = {}
    # Iterate over every group that has EITHER claims or status records, not
    # just by_group's keys -- a group where 100% of explanations were
    # ok_no_claims/error never gets a by_group entry at all (by_group only
    # gains a key when a line has status=="ok"), so looping over
    # by_group.items() alone silently drops that group from the report
    # entirely. That is precisely the kind of invisible-failure-group
    # scenario explanation_validity_rate exists to prevent -- caught during
    # pilot inspection when gpt2's attribution_retrieval_v2 group (all 9
    # pilot explanations were rule-list-continuation ok_no_claims) vanished
    # from the output instead of showing validity_rate=0.0.
    all_group_keys = sorted(set(by_group.keys()) | set(status_by_group.keys()))
    for key in all_group_keys:
        group_claims = by_group.get(key, [])
        model, variant, version = key
        support_record = semantic_support_metrics([c["judgement_record"] for c in group_claims])
        support_prompt = semantic_support_metrics([c["judgement_prompt"] for c in group_claims])

        claims_by_explanation = defaultdict(list)
        for c in group_claims:
            claims_by_explanation[c["user_id"]].append(c)

        personalization_record = personalization_claim_metrics(claims_by_explanation, judgement_key="judgement_record")
        personalization_prompt = personalization_claim_metrics(claims_by_explanation, judgement_key="judgement_prompt")
        uer_all_record = uer_all(claims_by_explanation, judgement_key="judgement_record")
        uer_all_prompt = uer_all(claims_by_explanation, judgement_key="judgement_prompt")

        claim_type_counts = Counter(c["claim_type"] for c in group_claims)

        causal = [c for c in group_claims if c["claim_type"] == "causal_connection" and c["judgement_record"] != "unverifiable"]
        n_ig_aligned = sum(1 for c in causal if c.get("ig_reference_aligned") is True)

        n_invalid_evidence_id = sum(1 for c in group_claims if not c.get("evidence_id_valid_record", True) or not c.get("evidence_id_valid_prompt", True))

        n_total_attempted = sum(status_by_group[key].values())
        validity = explanation_validity_rate(claims_by_explanation, n_total_attempted)

        result[f"{model}|{variant}|{version}"] = {
            "model": model, "variant": variant, "version": version,
            "explanation_outcomes": dict(status_by_group[key]),
            "n_explanations_evaluated": len(claims_by_explanation),
            "n_claims": len(group_claims),
            "claim_type_counts": dict(claim_type_counts),
            "n_judge_evidence_id_hallucinated": n_invalid_evidence_id,
            "explanation_validity": validity,
            "record": {**support_record, **personalization_record, **uer_all_record},
            "prompt": {**support_prompt, **personalization_prompt, **uer_all_prompt},
            "ig_reference_alignment_rate": (n_ig_aligned / len(causal)) if causal else None,
            "n_causal_connection_claims_evaluable": len(causal),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    lines = load_lines(args.claims)
    result = aggregate(lines)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    n_claim_lines = sum(1 for l in lines if l["status"] == "ok")
    n_errors = sum(1 for l in lines if l["status"] not in ("ok", "ok_no_claims") and l["status"].startswith("error"))
    print(f"Lines read: {len(lines)} (claims: {n_claim_lines}, explanation-level errors: {n_errors})")
    print(f"Aggregated across {len(result)} (model, variant, version) groups")
    print(f"Wrote {args.output}")
    for key, m in result.items():
        gr = f"{m['record']['G_semantic']:.3f}" if m["record"]["G_semantic"] is not None else "N/A"
        gp = f"{m['prompt']['G_semantic']:.3f}" if m["prompt"]["G_semantic"] is not None else "N/A"
        vr = m["explanation_validity"]["explanation_validity_rate"]
        vr_s = f"{vr:.3f}" if vr is not None else "N/A"
        print(f"  {key:50s} n_expl={m['n_explanations_evaluated']:4d} n_claims={m['n_claims']:4d} G_record={gr} G_prompt={gp} validity={vr_s}")


if __name__ == "__main__":
    main()
