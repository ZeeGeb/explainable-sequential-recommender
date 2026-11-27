# file: src/eval/semantic/create_rating_sample.py
"""
Builds the human-labeled reference set for judge validation (Stage 1 of
Experiment 4's two-stage evaluation: label first, validate the automated
judge against those labels, THEN trust it on the full dataset).

TWO sampling modes, after review, because they answer different questions:
  - stratified (--mode stratified, default ~250 claims): deliberately
    balanced across generator x version x claim_type x judge-verdict, so
    rare verdicts/claim-types get enough examples to compute meaningful
    per-class precision/recall. This is a DIAGNOSTIC sample -- it is NOT
    representative of the real claim distribution (e.g. "contradicted" is
    probably rare in the real data but intentionally oversampled here to
    test whether the judge can recognize it at all), and its overall
    agreement rate should not be reported as "the accuracy of the system"
    without that caveat.
  - representative (--mode representative, default ~100 claims): a plain
    uniform random draw from the real claim population, used ONLY to
    estimate population-level agreement under the actual distribution the
    full dataset will show -- do class-level error analysis on the
    stratified sample, population-level accuracy on this one.

Includes the actual evidence text each judgement was made against
(evidence_text_record/evidence_text_prompt, stored in claims.jsonl
specifically so this step doesn't need to recompute it) -- a human can't
meaningfully label a claim without seeing what the judge saw.

Labels independently, blind to the judge's own verdict/rationale: those
columns are included for the comparison step afterward, not meant to anchor
the human label.

Usage:
    python -m src.eval.semantic.create_rating_sample \\
        --claims results/semantic_eval/claims.jsonl \\
        --output results/semantic_eval/human_label_sample_stratified.csv \\
        --mode stratified --n 250

    python -m src.eval.semantic.create_rating_sample \\
        --claims results/semantic_eval/claims.jsonl \\
        --output results/semantic_eval/human_label_sample_representative.csv \\
        --mode representative --n 100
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


def load_claims(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and json.loads(line).get("claim_text")]


def stratified_sample(claims: List[Dict], n: int, seed: int = 7) -> List[Dict]:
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


def representative_sample(claims: List[Dict], n: int, seed: int = 13) -> List[Dict]:
    rng = random.Random(seed)
    return rng.sample(claims, min(n, len(claims)))


FIELDNAMES = [
    "sample_type", "model", "variant", "version", "user_id", "explanation_text",
    "claim_text", "claim_type",
    "evidence_text_shown", "judge_verdict", "judge_evidence_id", "judge_rationale",
    "human_label", "human_notes",
]


def _load_explanation_lookup(sample: List[Dict]) -> Dict:
    """Loads original explanation text for exactly the (model, variant,
    version) groups present in the sample, keyed by (model, variant,
    version, user_id) -- so each claim is labeled alongside the full
    explanation it was extracted from, not just the isolated claim_text
    (context matters for judging e.g. whether a vague claim is really
    "unverifiable" vs a specific one that got stripped of its referent).
    """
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


def write_sample(sample: List[Dict], sample_type: str, output: str) -> None:
    rng = random.Random(11)
    sample = list(sample)
    rng.shuffle(sample)  # interleave so labeling order doesn't correlate with model/verdict
    explanation_lookup = _load_explanation_lookup(sample)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for c in sample:
            writer.writerow({
                "sample_type": sample_type,
                "model": c["model"], "variant": c["variant"], "version": c["version"],
                "user_id": c["user_id"],
                "explanation_text": explanation_lookup.get((c["model"], c["variant"], c["version"], c["user_id"]), ""),
                "claim_text": _sanitize(c["claim_text"]), "claim_type": c["claim_type"],
                "evidence_text_shown": _sanitize(c.get("evidence_text_record", "")),
                "judge_verdict": c["judgement_record"], "judge_evidence_id": c.get("evidence_id_record", ""),
                "judge_rationale": _sanitize(c.get("rationale_record", "")),
                "human_label": "", "human_notes": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=["stratified", "representative"], default="stratified")
    parser.add_argument("--n", type=int, default=None, help="default 250 for stratified, 100 for representative")
    args = parser.parse_args()

    claims = load_claims(args.claims)
    n = args.n or (250 if args.mode == "stratified" else 100)
    sample = stratified_sample(claims, n) if args.mode == "stratified" else representative_sample(claims, n)
    write_sample(sample, args.mode, args.output)

    print(f"Wrote {len(sample)} claims ({args.mode} sample) to {args.output}")
    print("human_label should be one of: supported / contradicted / insufficient / unverifiable")
    print("Label independently before reading the judge_verdict/judge_rationale columns, to avoid anchoring.")
    if args.mode == "stratified":
        print("NOTE: this sample is deliberately NOT representative of the real claim distribution (rare "
              "verdicts/claim-types are oversampled for class-level error analysis) -- do not report its overall "
              "agreement rate as population-level accuracy. Use the 'representative' mode sample for that.")
    print("If you have a second annotator, have them label a COPY of this file independently before comparing/adjudicating (see validate_judge.py --labels2 / --adjudicate).")


if __name__ == "__main__":
    main()
