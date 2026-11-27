# file: src/eval/semantic/compare_judge_versions.py
"""
Runs two (model, prompt) judge configurations against the SAME dev-set rows
(see build_dev_set.py), on identical claim+evidence inputs, and reports
per-category accuracy against the adjudicated_label for both.

Originally built to compare prompt versions only (Rule 6 vs. the original
rubric), both of which failed their pre-registered acceptance test (see
entailment_judge.py's "RULE 6 EXPERIMENT HISTORY"). Generalized to also
vary the MODEL, holding the prompt fixed, for the follow-up experiment:
does a stronger judge model fix marketing_to_preference_error without
further prompt engineering? judge_claim() already took a `model` argument,
so this only needed a --old_model/--new_model pair of flags alongside the
existing --old_prompt/--new_prompt choice.

Decision rule (same structure regardless of what's being varied): proceed
to a held-out confirmation sample only if marketing_to_preference_error
accuracy improves AND no control category regresses
(correct_product_attribute, correct_historical_interaction,
insufficient_unrelated, contradicted_disagreement).

Requires OPENAI_API_KEY set in this shell (never hardcoded) -- same rule as
every other OpenAI-dependent script in this project.

Usage (prompt-only comparison, the original use case):
    python -m src.eval.semantic.compare_judge_versions \\
        --dev_set results/semantic_eval/dev_set.csv \\
        --output results/semantic_eval/dev_set_comparison.csv \\
        --old_prompt v1 --new_prompt rule6_v2

Usage (model comparison, prompt held constant at the validated baseline):
    python -m src.eval.semantic.compare_judge_versions \\
        --dev_set results/semantic_eval/dev_set.csv \\
        --output results/semantic_eval/dev_set_comparison_gpt41.csv \\
        --old_model gpt-4o-mini --new_model gpt-4.1 \\
        --old_prompt v1 --new_prompt v1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Dict, List

from src.eval.semantic.entailment_judge import (
    judge_claim,
    JUDGE_PROMPT,
    JUDGE_PROMPT_V1_FROZEN,
    JUDGE_PROMPT_RULE6_V1_FROZEN,
    JUDGE_PROMPT_RULE6_V2_FROZEN,
    JUDGE_PROMPT_RULE7_FROZEN,
)

PROMPT_VERSIONS = {
    "v1": JUDGE_PROMPT_V1_FROZEN,
    "rule6_v1": JUDGE_PROMPT_RULE6_V1_FROZEN,
    "rule6_v2": JUDGE_PROMPT_RULE6_V2_FROZEN,
    "rule7": JUDGE_PROMPT_RULE7_FROZEN,
    "current": JUDGE_PROMPT,
}

# Rule 7 targets causal_connection claims specifically (unlike Rule 6, whose
# target category spanned multiple claim_types within the dev set's
# category labels) -- so accuracy needs breaking down by claim_type too,
# not just by the dev-set's category label, to see causal_connection
# improvement in isolation from the other three claim types, all of which
# must NOT regress.
TARGET_CLAIM_TYPE_FOR_REGRESSION_EXEMPTION = "causal_connection"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dev_set", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--old_model", default="gpt-4o-mini")
    parser.add_argument("--new_model", default="gpt-4o-mini")
    parser.add_argument("--old_prompt", choices=sorted(PROMPT_VERSIONS), default="v1")
    parser.add_argument("--new_prompt", choices=sorted(PROMPT_VERSIONS), default="current")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it in this shell before running.")
    from openai import OpenAI
    client = OpenAI()

    old_prompt_template = PROMPT_VERSIONS[args.old_prompt]
    new_prompt_template = PROMPT_VERSIONS[args.new_prompt]

    with open(args.dev_set, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    # Accept either column name for the reference label: build_dev_set.py's
    # output uses "adjudicated_label"; create_policy_validation_sample.py
    # keeps "human_label" instead (so that file stays compatible with
    # validate_judge.py, which expects that exact name) -- this lets the
    # SAME confirmation-sample file work with both tools without a
    # conversion step.
    def _label(row: Dict) -> str:
        return row.get("adjudicated_label") or row.get("human_label") or ""

    rows = [r for r in all_rows if _label(r) and _label(r) != "NEEDS_REVIEW" and r.get("evidence_json")]
    n_skipped = len(all_rows) - len(rows)
    if n_skipped:
        print(f"Skipping {n_skipped} rows with no usable label (blank/NEEDS_REVIEW) or no evidence_json.")
    print(f"Comparing old=({args.old_model}, {args.old_prompt}) vs. new=({args.new_model}, {args.new_prompt}) "
          f"on {len(rows)} rows with a filled-in reference label.")

    out_rows = []
    by_category = defaultdict(lambda: {"old_correct": 0, "new_correct": 0, "total": 0})
    by_claim_type = defaultdict(lambda: {"old_correct": 0, "new_correct": 0, "total": 0})

    for r in rows:
        evidence = json.loads(r["evidence_json"])
        old = judge_claim(client, r["claim_text"], r["claim_type"], evidence,
                           model=args.old_model, prompt_template=old_prompt_template)
        new = judge_claim(client, r["claim_text"], r["claim_type"], evidence,
                           model=args.new_model, prompt_template=new_prompt_template)

        adjudicated = _label(r)
        old_correct = old["judgement"] == adjudicated
        new_correct = new["judgement"] == adjudicated

        cat = r.get("category", "uncategorized")
        by_category[cat]["total"] += 1
        by_category[cat]["old_correct"] += int(old_correct)
        by_category[cat]["new_correct"] += int(new_correct)

        ctype = r["claim_type"]
        by_claim_type[ctype]["total"] += 1
        by_claim_type[ctype]["old_correct"] += int(old_correct)
        by_claim_type[ctype]["new_correct"] += int(new_correct)

        out_rows.append({
            **r,
            "old_verdict": old["judgement"], "old_rationale": old["rationale"],
            "new_verdict": new["judgement"], "new_rationale": new["rationale"],
            "old_correct": old_correct, "new_correct": new_correct,
        })

    if out_rows:
        fieldnames = list(out_rows[0].keys())
        with open(args.output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in out_rows:
                writer.writerow(row)
        print(f"\nWrote detailed row-by-row comparison to {args.output}\n")

    print(f"{'category':32s} {'n':>4s} {'old_acc':>8s} {'new_acc':>8s}  change")
    total_old, total_new, total_n = 0, 0, 0
    for cat, stats in sorted(by_category.items()):
        n = stats["total"]
        if n == 0:
            continue
        old_acc = stats["old_correct"] / n
        new_acc = stats["new_correct"] / n
        total_old += stats["old_correct"]
        total_new += stats["new_correct"]
        total_n += n
        delta = new_acc - old_acc
        flag = "  <-- REGRESSION" if cat != "marketing_to_preference_error" and delta < 0 else ""
        print(f"{cat:32s} {n:4d} {old_acc:8.3f} {new_acc:8.3f}  {delta:+.3f}{flag}")
    if total_n:
        print(f"{'OVERALL':32s} {total_n:4d} {total_old/total_n:8.3f} {total_new/total_n:8.3f}")

    print(f"\n{'claim_type':32s} {'n':>4s} {'old_acc':>8s} {'new_acc':>8s}  change")
    for ctype, stats in sorted(by_claim_type.items()):
        n = stats["total"]
        if n == 0:
            continue
        old_acc = stats["old_correct"] / n
        new_acc = stats["new_correct"] / n
        delta = new_acc - old_acc
        flag = "  <-- REGRESSION" if ctype != TARGET_CLAIM_TYPE_FOR_REGRESSION_EXEMPTION and delta < 0 else ""
        print(f"{ctype:32s} {n:4d} {old_acc:8.3f} {new_acc:8.3f}  {delta:+.3f}{flag}")

    print("\nDecision rule: proceed to a held-out confirmation sample only if "
          "marketing_to_preference_error accuracy improved AND no control category regressed. "
          "Any control-category regression means the change is overcorrecting -- "
          "don't proceed to the full rerun.")
    print("\nFor a finer-grained read, inspect the per-row old_verdict/new_verdict/old_correct/new_correct "
          "columns in the output CSV -- equal category accuracy can still hide a fix in one row offset by a "
          "new error in another (exactly what happened between Rule 6 v1 and v2).")


if __name__ == "__main__":
    main()
