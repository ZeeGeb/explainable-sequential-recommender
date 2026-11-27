# file: src/eval/semantic/create_extraction_type_check_sample.py
"""
Independent extraction-QUALITY check, deliberately separate from the Rule 7
judging experiment -- per explicit instruction not to fix extraction typing
and judging in the same experiment, so improvement in one can't be
conflated with improvement in the other.

This does NOT measure extraction RECALL (create_extraction_validation_sample.py
already does that -- are claims missing entirely from a sentence). It
measures extraction TYPING precision: among claims the extractor assigned
a substantive type (user_preference / causal_connection / user_history /
target_product), how many are actually generic, hypothetical/conditional,
tautological, or echoed prompt-instruction fragments with no real checkable
content about a specific user/item/recommendation -- i.e. should have been
typed "other" and gotten judge_claim()'s automatic "unverifiable"
short-circuit, instead of being sent to the judge as if they were real
content.

Motivation: the 80-case independent validation sample (create_policy_
validation_sample.py) found 7/7 adjudicated-unverifiable claims had been
mistyped this way (e.g. "A user does like a specific item", and one literal
leaked instruction fragment, "If there is a clear relationship between a
user's past experience and the recommendation, use the same words or
phrases"). This script draws a fresh, broader, unbiased sample (not
pre-filtered to disagreement cases) to measure the rate of this error
across all extracted claims, not just the ones that happened to surface as
judge disagreements.

Excludes every claim already used in any prior labeling round, same
discipline as create_policy_validation_sample.py.

Usage:
    python -m src.eval.semantic.create_extraction_type_check_sample \\
        --claims results/semantic_eval/claims.jsonl \\
        --exclude results/semantic_eval/human_label_stratified.csv \\
                  results/semantic_eval/human_label_representative.csv \\
                  results/semantic_eval/dev_set.csv \\
                  results/semantic_eval/policy_validation_sample.csv \\
        --output results/semantic_eval/extraction_type_check_sample.csv \\
        --n 60
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def _sanitize(text) -> str:
    """Same defensive UTF-8 sanitization used throughout src/eval/semantic/."""
    if not isinstance(text, str):
        return text
    return text.encode("utf-8", errors="replace").decode("utf-8")


def load_claims(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and json.loads(line).get("claim_text")]


def _load_exclusion_set(paths: List[str]) -> Set[Tuple[str, str, str, str, str]]:
    excluded = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                excluded.add((row["model"], row["variant"], row["version"], row["user_id"], row["claim_text"]))
    return excluded


def _load_explanation_lookup(sample: List[Dict]) -> Dict:
    from src.eval.semantic.run_claim_evaluation import RESULT_PATHS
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


def stratified_sample(claims: List[Dict], n: int, seed: int = 211) -> List[Dict]:
    """Stratified by (model, claim_type) -- ensures both 'other' and every
    substantive type are represented across generators, so the sample can
    estimate the mistyping rate rather than being dominated by whichever
    generator/type happens to produce the most claims.
    """
    rng = random.Random(seed)
    strata = defaultdict(list)
    for c in claims:
        strata[(c["model"], c["claim_type"])].append(c)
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
    "model", "variant", "version", "user_id", "explanation_text",
    "claim_text", "extracted_claim_type",
    "is_substantive", "correct_type", "notes",
]


def write_sample(sample: List[Dict], output: str) -> None:
    rng = random.Random(89)
    sample = list(sample)
    rng.shuffle(sample)
    explanation_lookup = _load_explanation_lookup(sample)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for c in sample:
            writer.writerow({
                "model": c["model"], "variant": c["variant"], "version": c["version"],
                "user_id": c["user_id"],
                "explanation_text": explanation_lookup.get((c["model"], c["variant"], c["version"], c["user_id"]), ""),
                "claim_text": _sanitize(c["claim_text"]), "extracted_claim_type": c["claim_type"],
                "is_substantive": "", "correct_type": "", "notes": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--exclude", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=60)
    args = parser.parse_args()

    all_claims = load_claims(args.claims)
    excluded = _load_exclusion_set(args.exclude)
    fresh = [
        c for c in all_claims
        if (c["model"], c["variant"], c["version"], c["user_id"], c["claim_text"]) not in excluded
    ]

    print(f"{len(all_claims)} total extracted claims in {args.claims}")
    print(f"{len(excluded)} claims excluded (already used in prior labeling rounds)")
    print(f"{len(fresh)} claims available for a fresh sample")

    sample = stratified_sample(fresh, args.n)
    write_sample(sample, args.output)

    print(f"\nWrote {len(sample)} claims to {args.output}")
    print("For each row:")
    print("  1. Read claim_text with explanation_text for context.")
    print("  2. is_substantive: 'true' if this makes a genuine, specific, checkable assertion about a")
    print("     particular user/item/recommendation; 'false' if it is generic, hypothetical/conditional,")
    print("     tautological, or an echoed prompt-instruction fragment with no real checkable content.")
    print("  3. If is_substantive=false but extracted_claim_type is NOT 'other', that is a mistyping error --")
    print("     leave correct_type blank (the answer is just 'other'). If is_substantive=true but")
    print("     extracted_claim_type IS 'other' (the extractor over-flagged a real claim), write what it")
    print("     should have been typed in correct_type.")
    print("\nThis measures extraction TYPING precision, independent of the Rule 7 judging experiment --")
    print("do not use this sample to tune or justify any judge-prompt change.")


if __name__ == "__main__":
    main()
