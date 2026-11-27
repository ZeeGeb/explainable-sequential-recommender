# file: src/eval/semantic/build_dev_set.py
"""
Builds the ~30-50 row development set for validating Rule 6 (the
marketing-to-preference inference fix) via a frozen old-vs-new judge
comparison (compare_judge_versions.py), per the agreed execution plan: do
NOT immediately rerun all 8,211 claims -- first prove the fix helps on a
small, carefully composed set covering five categories:
  1. marketing_to_preference_error -- user_preference/causal_connection
     disagreements (human=insufficient, judge=supported). This is Rule 6's
     target failure mode, but NOT every row here is guaranteed to actually
     be that pattern (the 8-case manual audit found some "disagreements"
     were human mislabels instead) -- these rows are marked NEEDS_REVIEW
     and must be read and adjudicated by hand before comparison.
  2. correct_product_attribute -- target_product claims where human and
     judge already agreed "supported". A CONTROL: Rule 6 only touches
     user_preference/causal_connection claims, so these should be
     completely unaffected -- if they're not, Rule 6 is overreaching.
  3. correct_historical_interaction -- user_history claims where human and
     judge already agreed "supported" (same control rationale).
  4. insufficient_unrelated -- claims where human and judge already agreed
     "insufficient" (not matching the marketing pattern). A CONTROL that
     Rule 6 must not flip to "supported" or "insufficient"-for-wrong-reasons.
  5. contradicted_disagreement -- rows where the judge said "contradicted".
     NOT an agreement control like 2-4: across both labeled samples,
     human_label is NEVER "contradicted" (confirmed via the confusion
     matrices -- n_human=0 for that label in both), so every one of these
     is a genuine judge/human disagreement, not a settled case. Marked
     NEEDS_REVIEW same as category 1 -- an earlier version of this script
     wrongly auto-adjudicated these via human_label, silently assuming the
     human was right without the scrutiny applied everywhere else in this
     validation effort.

Categories 2-4 need NO manual re-adjudication: human and judge already
agreed, so that shared label IS the adjudicated answer. Categories 1 and 5
need fresh review.

Also prints a PREVALENCE count: of ALL user_preference/causal_connection
disagreements (human=insufficient, judge=supported) across both the
stratified and representative labeled samples -- not just the 8 manually
audited so far -- to check whether the marketing-inference pattern
plausibly explains most of the ~72 insufficient-mislabeled-supported cases,
or just a handful, before concluding this is the primary driver.

Re-derives STRUCTURED evidence (the real {"id","item_id","text"} list
judge_claim() needs) via evidence_registry.build_evidence_record, rather
than trusting the flattened/truncated evidence_text_shown display string
already in the CSV -- this needs the dataset/config, so it runs on
SageMaker like the rest of this pipeline.

Usage:
    python -m src.eval.semantic.build_dev_set \\
        --stratified results/semantic_eval/human_label_stratified.csv \\
        --representative results/semantic_eval/human_label_representative.csv \\
        --config configs/beauty_dev.yaml \\
        --output results/semantic_eval/dev_set.csv \\
        --n_per_category 8
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from typing import Dict, List, Optional

import yaml

from src.eval.semantic.evidence_registry import EvidenceIndex, build_evidence_record
from src.eval.semantic.run_claim_evaluation import RESULT_PATHS, _prompt_variant


def _load_rows(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _evidence_for_claim(record: Dict, prompt_variant: str, claim_type: str, evidence_index: EvidenceIndex) -> List[Dict]:
    ev = build_evidence_record(record, prompt_variant, evidence_index)
    if claim_type == "target_product":
        return ev["target_evidence"] + [ev["target_metadata_record"]]
    return ev["user_evidence_record"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stratified", required=True)
    parser.add_argument("--representative", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n_per_category", type=int, default=8)
    args = parser.parse_args()

    rows = _load_rows(args.stratified) + _load_rows(args.representative)
    rows = [r for r in rows if r.get("human_label")]

    marketing_candidates = [
        r for r in rows if r["claim_type"] in ("user_preference", "causal_connection")
        and r["human_label"] == "insufficient" and r["judge_verdict"] == "supported"
    ]
    correct_product = [
        r for r in rows if r["claim_type"] == "target_product"
        and r["human_label"] == "supported" and r["judge_verdict"] == "supported"
    ]
    correct_history = [
        r for r in rows if r["claim_type"] == "user_history"
        and r["human_label"] == "supported" and r["judge_verdict"] == "supported"
    ]
    insufficient_unrelated = [
        r for r in rows if r["human_label"] == "insufficient" and r["judge_verdict"] == "insufficient"
    ]
    # NOT an agreement category like the three above -- across both labeled
    # samples human_label is NEVER "contradicted" (confirmed: n_human=0 for
    # that label in both confusion matrices), so every row where the judge
    # said "contradicted" is, by construction, a judge/human DISAGREEMENT,
    # not a settled case. Treating it as auto-adjudicated via human_label
    # (as an earlier version of this script did) would silently assume the
    # human is right without the same scrutiny applied to every other
    # disagreement in this whole validation effort -- so these are marked
    # NEEDS_REVIEW below, same as marketing_to_preference_error.
    contradicted_disagreement = [r for r in rows if r["judge_verdict"] == "contradicted"]

    n_pref_causal_total = sum(1 for r in rows if r["claim_type"] in ("user_preference", "causal_connection"))
    print("=== PREVALENCE CHECK ===")
    print(f"{len(marketing_candidates)} user_preference/causal_connection disagreements "
          f"(human=insufficient, judge=supported) out of {n_pref_causal_total} total "
          f"user_preference/causal_connection labeled claims, {len(rows)} labeled rows overall.")
    print("NOTE: this counts CANDIDATES matching the error signature, not confirmed marketing-pattern "
          "errors -- some fraction will turn out to be human mislabels on manual review, same as the "
          "original 8-case audit found. Read the NEEDS_REVIEW rows below before trusting this as a rate.")
    print(f"(context: {len(correct_product)} agreed-supported target_product, "
          f"{len(correct_history)} agreed-supported user_history, "
          f"{len(insufficient_unrelated)} agreed-insufficient, "
          f"{len(contradicted_disagreement)} rows where the judge said 'contradicted' -- NONE of these are "
          f"agreements, since human_label is never 'contradicted' in either labeled sample)")
    print()

    rng = random.Random(42)
    for bucket in (marketing_candidates, correct_product, correct_history, insufficient_unrelated, contradicted_disagreement):
        rng.shuffle(bucket)

    n = args.n_per_category
    selected = {
        "marketing_to_preference_error": marketing_candidates[:n],
        "correct_product_attribute": correct_product[:n],
        "correct_historical_interaction": correct_history[:n],
        "insufficient_unrelated": insufficient_unrelated[:n],
        "contradicted_disagreement": contradicted_disagreement[:n],
    }
    # Categories needing fresh human adjudication (judge and human did not
    # already agree) -- everything else below is a trivially-settled control.
    NEEDS_REVIEW_CATEGORIES = {"marketing_to_preference_error", "contradicted_disagreement"}

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evidence_index = EvidenceIndex(cfg)

    record_cache: Dict = {}

    def _get_record(model: str, variant: str, version: str, user_id: str) -> Optional[Dict]:
        key = (model, variant, version)
        if key not in record_cache:
            path = RESULT_PATHS.get(key)
            if path is None:
                record_cache[key] = {}
            else:
                with open(path, encoding="utf-8") as f:
                    record_cache[key] = {r["user_id"]: r for r in json.load(f)}
        return record_cache[key].get(user_id)

    out_rows = []
    for category, cat_rows in selected.items():
        for r in cat_rows:
            record = _get_record(r["model"], r["variant"], r["version"], r["user_id"])
            if record is None:
                continue
            prompt_variant = _prompt_variant(r["variant"], r["version"])
            evidence = _evidence_for_claim(record, prompt_variant, r["claim_type"], evidence_index)
            out_rows.append({
                "category": category,
                "model": r["model"], "variant": r["variant"], "version": r["version"], "user_id": r["user_id"],
                "claim_text": r["claim_text"], "claim_type": r["claim_type"],
                "evidence_json": json.dumps(evidence, ensure_ascii=False),
                "original_judge_verdict": r["judge_verdict"], "original_human_label": r["human_label"],
                "adjudicated_label": "NEEDS_REVIEW" if category in NEEDS_REVIEW_CATEGORIES else r["human_label"],
                "notes": "",
            })

    fieldnames = ["category", "model", "variant", "version", "user_id", "claim_text", "claim_type",
                  "evidence_json", "original_judge_verdict", "original_human_label", "adjudicated_label", "notes"]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

    n_needs_review = sum(1 for r in out_rows if r["adjudicated_label"] == "NEEDS_REVIEW")
    print(f"Wrote {len(out_rows)} dev-set rows to {args.output} ({n_needs_review} need manual adjudication, "
          f"across categories: {sorted(NEEDS_REVIEW_CATEGORIES)}).")
    print("For each NEEDS_REVIEW row: read claim_text + evidence_json, decide the TRUE correct verdict -- "
          "for marketing_to_preference_error rows this is usually 'insufficient' (but confirm; it could be a "
          "genuine human mislabel instead, as 4 of the original 8 turned out to be); for "
          "contradicted_disagreement rows, check whether the evidence actually states something that directly "
          "conflicts with the claim (rare) or whether the judge over-called 'contradicted' from merely silent/"
          "unrelated evidence (rule 1's failure mode, likely the more common case here) -- then "
          "overwrite adjudicated_label before running compare_judge_versions.py.")


if __name__ == "__main__":
    main()
