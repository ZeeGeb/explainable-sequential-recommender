# file: src/eval/semantic/create_policy_validation_sample.py
"""
Builds a FRESH, independently-adjudicated validation sample for judge
reliability -- per the explicit recommendation after two failed Rule 6
revisions and a failed GPT-4.1 substitution: the 33-claim development set
(build_dev_set.py) was "deliberately selected and repeatedly used for
debugging" and must not double as the final benchmark, since iterating
against the same examples risks overfitting both the rubric AND our own
reference labels to that specific set.

Scoped to user_preference and causal_connection claims specifically --
every investigated disagreement (Rule 6 v1, Rule 6 v2, GPT-4.1) concentrated
there, and that is exactly what docs/annotation_policy.md (which this
sample should be labeled under) addresses. target_product/user_history
claims are out of scope -- no disagreement pattern was ever found there.

Excludes every claim already used in ANY prior labeling round --
human_label_stratified.csv, human_label_representative.csv, and
dev_set.csv -- identified by (model, variant, version, user_id,
claim_text), so this sample is guaranteed independent of everything used
so far to debug the judge or tune Rule 6.

Stratifies by (model, version, judgement_record), same approach as
create_rating_sample.py, so rare verdicts aren't crowded out by the
dominant "insufficient" class.

Also writes a structured `evidence_json` column (the real {"id","item_id",
"text"} list, re-derived via evidence_registry.build_evidence_record --
same approach as build_dev_set.py) alongside the human-readable
`evidence_text_shown` -- so the SAME completed-and-labeled file can later
be fed straight into compare_judge_versions.py to re-run a frozen judge
prompt against it (e.g. confirming Rule 7 on a sample that never informed
Rule 7's wording), without a separate conversion step. Requires --config
for this (the dataset config EvidenceIndex needs).

Usage:
    python -m src.eval.semantic.create_policy_validation_sample \\
        --claims results/semantic_eval/claims.jsonl \\
        --config configs/beauty_dev.yaml \\
        --exclude results/semantic_eval/human_label_stratified.csv \\
                  results/semantic_eval/human_label_representative.csv \\
                  results/semantic_eval/dev_set.csv \\
                  results/semantic_eval/policy_validation_sample.csv \\
        --output results/semantic_eval/policy_confirmation_sample.csv \\
        --n 60
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import yaml

from src.eval.semantic.evidence_registry import EvidenceIndex, build_evidence_record
from src.eval.semantic.run_claim_evaluation import RESULT_PATHS, _prompt_variant

SCOPED_CLAIM_TYPES = {"user_preference", "causal_connection"}


def _sanitize(text) -> str:
    """Same defensive UTF-8 sanitization as create_rating_sample.py /
    create_extraction_validation_sample.py -- guards against lone surrogate
    codepoints from scraped review text breaking the output CSV's encoding.
    """
    if not isinstance(text, str):
        return text
    return text.encode("utf-8", errors="replace").decode("utf-8")


def load_claims(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [
            json.loads(line) for line in f
            if line.strip() and json.loads(line).get("claim_text")
            and json.loads(line).get("claim_type") in SCOPED_CLAIM_TYPES
        ]


def _load_exclusion_set(paths: List[str]) -> Set[Tuple[str, str, str, str, str]]:
    """Every (model, variant, version, user_id, claim_text) tuple that
    appears in ANY previously-used labeling file -- the two human-label
    samples and the Rule-6 dev set all share these five columns.
    """
    excluded = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                excluded.add((row["model"], row["variant"], row["version"], row["user_id"], row["claim_text"]))
    return excluded


def _load_explanation_lookup(sample: List[Dict]) -> Dict:
    """Same pattern as create_rating_sample.py: re-derive original
    explanation text for exactly the (model, variant, version) groups
    present in the sample, keyed by (model, variant, version, user_id).
    """
    needed_groups = {(c["model"], c["variant"], c["version"]) for c in sample}
    lookup = {}
    for group in needed_groups:
        path = RESULT_PATHS.get(group)
        if path is None:
            continue
        with open(path, encoding="utf-8") as f:
            for r in json.load(f):
                lookup[(group[0], group[1], group[2], r["user_id"])] = _sanitize(r.get("explanation", ""))
    return lookup


def _load_record_lookup(sample: List[Dict]) -> Dict:
    """Same (model, variant, version) -> {user_id: full original record}
    lookup build_dev_set.py uses, needed to re-derive structured evidence
    (build_evidence_record wants the full record, not just claims.jsonl's
    flattened/truncated evidence_text_record string)."""
    needed_groups = {(c["model"], c["variant"], c["version"]) for c in sample}
    lookup = {}
    for group in needed_groups:
        path = RESULT_PATHS.get(group)
        if path is None:
            continue
        with open(path, encoding="utf-8") as f:
            lookup[group] = {r["user_id"]: r for r in json.load(f)}
    return lookup


def _evidence_for_claim(record: Dict, prompt_variant: str, claim_type: str, evidence_index: EvidenceIndex) -> List[Dict]:
    """Same logic as build_dev_set.py: pick the user- or target-evidence
    view judge_claim() would actually be permitted to cite for this
    claim_type."""
    ev = build_evidence_record(record, prompt_variant, evidence_index)
    if claim_type == "target_product":
        return ev["target_evidence"] + [ev["target_metadata_record"]]
    return ev["user_evidence_record"]


def stratified_sample(claims: List[Dict], n: int, seed: int = 101) -> List[Dict]:
    rng = random.Random(seed)
    strata = defaultdict(list)
    for c in claims:
        key = (c["model"], c["version"], c["claim_type"], c["judgement_record"])
        strata[key].append(c)
    for bucket in strata.values():
        rng.shuffle(bucket)

    sample = []
    stratum_keys = list(strata.keys())
    rng.shuffle(stratum_keys)
    i = 0
    while len(sample) < n and any(strata[k] for k in stratum_keys):
        key = stratum_keys[i % len(stratum_keys)]
        if strata[key]:
            sample.append(strata[key].pop())
        i += 1
    return sample


FIELDNAMES = [
    "category", "model", "variant", "version", "user_id", "explanation_text",
    "claim_text", "claim_type", "evidence_json",
    "evidence_text_shown", "judge_verdict", "judge_evidence_id", "judge_rationale",
    "claim_subtype", "human_label", "notes",
]


def write_sample(sample: List[Dict], output: str, evidence_index: Optional[EvidenceIndex] = None) -> None:
    """evidence_index: if provided (i.e. --config was given), also populates
    evidence_json with the real structured evidence list, so this file can
    later be fed straight into compare_judge_versions.py once labeled. If
    omitted, evidence_json is left blank and the file is still usable for
    validate_judge.py (which only needs evidence_text_shown/judge_verdict/
    human_label).
    """
    rng = random.Random(53)
    sample = list(sample)
    rng.shuffle(sample)  # interleave so labeling order doesn't correlate with model/verdict
    explanation_lookup = _load_explanation_lookup(sample)
    record_lookup = _load_record_lookup(sample) if evidence_index is not None else {}
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for c in sample:
            evidence_json = ""
            if evidence_index is not None:
                group = (c["model"], c["variant"], c["version"])
                record = record_lookup.get(group, {}).get(c["user_id"])
                if record is not None:
                    prompt_variant = _prompt_variant(c["variant"], c["version"])
                    evidence = _evidence_for_claim(record, prompt_variant, c["claim_type"], evidence_index)
                    evidence_json = json.dumps(evidence, ensure_ascii=False)
            writer.writerow({
                "category": "policy_confirmation",
                "model": c["model"], "variant": c["variant"], "version": c["version"],
                "user_id": c["user_id"],
                "explanation_text": explanation_lookup.get((c["model"], c["variant"], c["version"], c["user_id"]), ""),
                "claim_text": _sanitize(c["claim_text"]), "claim_type": c["claim_type"],
                "evidence_json": evidence_json,
                "evidence_text_shown": _sanitize(c.get("evidence_text_record", "")),
                "judge_verdict": c["judgement_record"], "judge_evidence_id": c.get("evidence_id_record", ""),
                "judge_rationale": _sanitize(c.get("rationale_record", "")),
                "claim_subtype": "", "human_label": "", "notes": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--config", default=None,
                         help="dataset config, e.g. configs/beauty_dev.yaml -- if given, also populates "
                              "evidence_json so this file can later feed compare_judge_versions.py directly")
    parser.add_argument("--exclude", nargs="+", required=True,
                         help="CSV files of already-used claims to exclude (prior human-label samples, dev set)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=80)
    args = parser.parse_args()

    all_claims = load_claims(args.claims)
    excluded = _load_exclusion_set(args.exclude)
    fresh = [
        c for c in all_claims
        if (c["model"], c["variant"], c["version"], c["user_id"], c["claim_text"]) not in excluded
    ]

    print(f"{len(all_claims)} total user_preference/causal_connection claims in {args.claims}")
    print(f"{len(excluded)} claims excluded (already used in: {', '.join(args.exclude)})")
    print(f"{len(fresh)} claims available for a genuinely fresh sample")

    sample = stratified_sample(fresh, args.n)

    evidence_index = None
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        evidence_index = EvidenceIndex(cfg)

    write_sample(sample, args.output, evidence_index)

    print(f"\nWrote {len(sample)} claims to {args.output}")
    print("Label under docs/annotation_policy.md:")
    print("  1. Classify claim_subtype FIRST (observed_interaction / demonstrated_interest / "
          "specific_preference / causal_claim / other) before deciding a verdict.")
    print("  2. Fill human_label independently -- before reading judge_verdict/judge_rationale.")
    print("  3. If evidence is about a different item than the claim's subject, label insufficient "
          "and write 'cross_product_mismatch' in notes.")
    print("Then run: python -m src.eval.semantic.validate_judge --labels <this file>")
    print("to evaluate the frozen GPT-4o-mini + original-rubric baseline against this independent sample.")
    if evidence_index is not None:
        print("evidence_json populated -- once labeled, this file can also be fed directly into "
              "compare_judge_versions.py (--dev_set <this file>) to test a frozen prompt version "
              "(e.g. rule7) against these independent labels.")


if __name__ == "__main__":
    main()
