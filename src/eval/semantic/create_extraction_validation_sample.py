# file: src/eval/semantic/create_extraction_validation_sample.py
"""
Validates claim EXTRACTION recall, not just judge accuracy -- a gap in the
original design, caught on review: the entailment judge can score 100% on
whatever claims were extracted while the extractor silently drops an
unsupported claim buried in a compound sentence (e.g. "you bought Gillette
products, prefer sensitive-skin products, and this razor has durable
blades" -- if only the third clause gets extracted, the judge never even
sees the two unsupported personalization claims to catch them). A good
entailment judge cannot compensate for systematically missing claims.

Samples whole EXPLANATIONS (not already-extracted claims, unlike
create_rating_sample.py), stratified across generator x version, with the
automated extraction shown ALONGSIDE blank space for a human to
independently write down every claim they see in the raw explanation text.
Write the human list BEFORE reading the "automated_claims" column, to avoid
anchoring on what the extractor already found.

Usage:
    python -m src.eval.semantic.create_extraction_validation_sample \\
        --claims results/semantic_eval/claims.jsonl \\
        --output results/semantic_eval/extraction_validation_sample.csv \\
        --n 60
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from typing import Dict, List


def _sanitize(text) -> str:
    """Defensively strips any invalid/unpairable Unicode -- e.g. a lone
    surrogate codepoint (half of a 4-byte emoji) that can end up embedded in
    scraped Amazon review/title text upstream. Python's str type can hold
    such a codepoint without ever raising (str is just a sequence of code
    points, not validated UTF-16/UTF-8), so it survives json.load/json.dumps
    silently -- but a strict UTF-8 encode of it fails, which is what made
    the previously-generated CSVs register as "not UTF-8 encoded" in
    external viewers/uploaders even though writing them didn't crash.
    Round-tripping through encode(errors="replace")/decode guarantees the
    value that actually reaches the CSV is valid UTF-8, regardless of what
    was in the source data.
    """
    if not isinstance(text, str):
        return text
    return text.encode("utf-8", errors="replace").decode("utf-8")


def load_explanations(path: str) -> Dict:
    """Groups claims.jsonl back up by explanation (model, variant, version,
    user_id), reconstructing each explanation's full automated claim list.
    Only explanations with status "ok" (at least attempted extraction) are
    included; "error" status explanations have no claims to validate.
    """
    by_explanation = defaultdict(list)
    explanation_text = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["model"], r["variant"], r["version"], r["user_id"])
            if r["status"] == "ok":
                by_explanation[key].append({"claim_text": _sanitize(r["claim_text"]), "claim_type": r["claim_type"]})
    return by_explanation


def _load_explanation_lookup(sample_keys: List) -> Dict:
    """Loads original explanation text for exactly the (model, variant,
    version) groups that appear in the sample -- not all 17 RESULT_PATHS
    files -- keyed by the full (model, variant, version, user_id) tuple, so
    labelers get the explanation inline instead of looking it up by hand
    for every row.
    """
    from src.eval.semantic.run_claim_evaluation import RESULT_PATHS
    needed_groups = {(m, v, ver) for m, v, ver, _ in sample_keys}
    lookup = {}
    for group in needed_groups:
        path = RESULT_PATHS.get(group)
        if path is None:
            continue
        with open(path, encoding="utf-8") as f:
            for r in json.load(f):
                lookup[(group[0], group[1], group[2], r["user_id"])] = _sanitize(r.get("explanation", ""))
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=60)
    args = parser.parse_args()

    by_explanation = load_explanations(args.claims)
    keys = list(by_explanation.keys())

    rng = random.Random(17)
    strata = defaultdict(list)
    for k in keys:
        model, variant, version, user_id = k
        strata[(model, version)].append(k)
    for bucket in strata.values():
        rng.shuffle(bucket)

    sample_keys = []
    stratum_keys = list(strata.keys())
    rng.shuffle(stratum_keys)
    i = 0
    while len(sample_keys) < args.n and any(strata[s] for s in stratum_keys):
        s = stratum_keys[i % len(stratum_keys)]
        if strata[s]:
            sample_keys.append(strata[s].pop())
        i += 1

    explanation_lookup = _load_explanation_lookup(sample_keys)

    fieldnames = [
        "model", "variant", "version", "user_id", "explanation_text",
        "automated_claims_json", "n_automated_claims",
        "human_claims_list", "n_human_claims",
        "n_matched", "n_matched_correct_type",
        "human_notes",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sample_keys:
            model, variant, version, user_id = key
            claims = by_explanation[key]
            writer.writerow({
                "model": model, "variant": variant, "version": version, "user_id": user_id,
                "explanation_text": explanation_lookup.get(key, ""),
                "automated_claims_json": json.dumps(claims, ensure_ascii=False),
                "n_automated_claims": len(claims),
                "human_claims_list": "", "n_human_claims": "",
                "n_matched": "", "n_matched_correct_type": "",
                "human_notes": "",
            })

    print(f"Wrote {len(sample_keys)} explanations to {args.output}")
    print("Two-pass workflow per row:")
    print("  1. BLIND PASS: read explanation_text WITHOUT looking at automated_claims_json, and write down every")
    print("     distinct factual claim you independently identify in human_claims_list (semicolon-separated);")
    print("     fill in n_human_claims.")
    print("  2. COMPARISON PASS: now look at automated_claims_json. Count n_matched = how many automated claims")
    print("     correspond to a semantically equivalent claim in your human list (paraphrases count as a match).")
    print("     Count n_matched_correct_type = of those matches, how many also got the right claim_type.")
    print("  Then run validate_extraction.py to compute precision/recall/type-accuracy across the sample.")


if __name__ == "__main__":
    main()
