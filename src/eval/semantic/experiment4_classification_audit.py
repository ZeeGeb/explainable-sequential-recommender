# file: src/eval/semantic/experiment4_classification_audit.py
"""
Independent audit of the proposed 235-claim classification
(experiment4_validation_human_PROPOSED.csv), per the explicit instruction
that the remaining 232 labels (everything but the 3 explicit_unique cases,
already independently sequence-validated) "have not all been independently
manually verified" and need "a blinded stratified review, including
borderline generic/category claims, before treating the class counts as
final."

Two subcommands:

  sample  -- produces a BLIND re-review file (identical columns/content to
      the original experiment4_validation_human.csv export -- claim_text,
      full explanation_text, historical_items_full, target context -- with
      NO exposure to the proposed classification, to avoid anchoring a
      fresh independent judgment on a prior one) plus a SEPARATE held-out
      key file (claim_id -> proposed classification/semantic_grounded/
      historical_item_id) that should not be opened until after the blind
      relabeling is complete.

      Stratification, not a uniform random sample:
        - ALL 3 explicit_unique_historical_reference claims (the stakes of
          a misclassification here are the highest -- it's the entire
          eligible-user count).
        - ALL 4 brand_level_not_unique_item claims (small population,
          cheap to review exhaustively).
        - ALL 44 not_identifiable claims (a false not_identifiable --i.e.
          a real reference miscategorized as "nothing identifiable" --
          is exactly the kind of error that could change the n=0
          eligible-user finding, so this class gets full review too,
          not sampling).
        - generic_or_category_reference (184, too large to review
          exhaustively) is SAMPLED, deliberately oversampling the
          "unverified" semantic_grounded sub-tier (91 claims with zero
          underlying lexical evidence -- pure named-theme assertions) over
          the "true" sub-tier (93 claims with at least one real, matched
          distinctive word against an actual historical item) -- the
          unverified sub-tier is the one explicitly flagged as needing
          separate verification, not the automatically-assumed-true one.

  compare -- takes the completed blind relabeling plus the held-out key,
      computes raw agreement and Cohen's kappa on human_classification
      (the standard inter-rater agreement statistic used throughout this
      project's other validation rounds), and lists every disagreement in
      full for direct inspection -- never just a summary number.

Usage:
    python -m src.eval.semantic.experiment4_classification_audit sample \\
        --human_export results/ig_audit/experiment4_validation_human.csv \\
        --proposed results/ig_audit/experiment4_validation_human_PROPOSED.csv \\
        --sample_output results/ig_audit/experiment4_audit_sample_BLIND.csv \\
        --key_output results/ig_audit/experiment4_audit_sample_KEY.csv \\
        --n_generic_unverified 50 --n_generic_true 20

    # after experiment4_audit_sample_BLIND.csv is independently relabeled:
    python -m src.eval.semantic.experiment4_classification_audit compare \\
        --relabeled results/ig_audit/experiment4_audit_sample_BLIND_LABELED.csv \\
        --key results/ig_audit/experiment4_audit_sample_KEY.csv \\
        --output results/ig_audit/experiment4_audit_agreement.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from typing import Dict, List

VALID_CLASSES = {
    "explicit_unique_historical_reference", "brand_level_not_unique_item",
    "generic_or_category_reference", "not_identifiable",
}


def load_csv(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_sample(proposed_rows: List[Dict], n_not_identifiable: int, n_brand: int,
                  n_generic_unverified: int, n_generic_true: int, seed: int) -> List[str]:
    """Returns the list of claim_ids to include, stratified as documented
    in the module docstring. Every explicit_unique and brand_level claim is
    included by default (small populations, high stakes); not_identifiable
    defaults to full inclusion too unless explicitly capped.
    """
    rng = random.Random(seed)
    by_class: Dict[str, List[Dict]] = {}
    for r in proposed_rows:
        by_class.setdefault(r["human_classification"], []).append(r)

    ids: List[str] = []
    ids += [r["claim_id"] for r in by_class.get("explicit_unique_historical_reference", [])]
    brand = by_class.get("brand_level_not_unique_item", [])
    ids += [r["claim_id"] for r in (brand if n_brand is None else rng.sample(brand, min(n_brand, len(brand))))]

    not_id = by_class.get("not_identifiable", [])
    ids += [r["claim_id"] for r in (not_id if n_not_identifiable is None else rng.sample(not_id, min(n_not_identifiable, len(not_id))))]

    generic = by_class.get("generic_or_category_reference", [])
    unverified = [r for r in generic if r["semantic_grounded"] == "unverified"]
    verified_true = [r for r in generic if r["semantic_grounded"] == "true"]
    ids += [r["claim_id"] for r in rng.sample(unverified, min(n_generic_unverified, len(unverified)))]
    ids += [r["claim_id"] for r in rng.sample(verified_true, min(n_generic_true, len(verified_true)))]

    return ids


def write_blind_sample(human_export_rows: List[Dict], claim_ids: List[str], output: str, seed: int) -> None:
    by_id = {r["claim_id"]: r for r in human_export_rows}
    rows = [by_id[cid] for cid in claim_ids if cid in by_id]
    missing = [cid for cid in claim_ids if cid not in by_id]
    if missing:
        print(f"WARNING: {len(missing)} claim_id(s) from the sample not found in the human_export file: {missing[:10]}")

    rng = random.Random(seed + 1)  # different seed from the stratification draw, so review order doesn't correlate with stratum
    rng.shuffle(rows)

    fieldnames = list(human_export_rows[0].keys())
    with open(output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            # re-blank any prior labels -- including provisional_classification/
            # provisional_notes carried over from the ORIGINAL 37-claim review:
            # even one's own earlier judgment can anchor a "fresh" independent
            # read, so a genuinely blind re-check hides those too, not just
            # the current proposed classification.
            blanked = dict(row)
            for col in ("human_classification", "semantic_grounded", "historical_item_id", "human_notes",
                        "provisional_classification", "provisional_notes"):
                blanked[col] = ""
            w.writerow(blanked)
    print(f"Wrote {len(rows)} claims to {output} for BLIND independent relabeling "
          f"(no exposure to the proposed classification -- fill in human_classification "
          f"[{', '.join(sorted(VALID_CLASSES))}], semantic_grounded [true/false], "
          f"historical_item_id [only for explicit_unique_historical_reference], human_notes).")


def write_key(proposed_rows: List[Dict], claim_ids: List[str], output: str) -> None:
    by_id = {r["claim_id"]: r for r in proposed_rows}
    fieldnames = ["claim_id", "proposed_classification", "proposed_semantic_grounded", "proposed_historical_item_id"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cid in claim_ids:
            r = by_id.get(cid)
            if r is None:
                continue
            w.writerow({
                "claim_id": cid, "proposed_classification": r["human_classification"],
                "proposed_semantic_grounded": r["semantic_grounded"],
                "proposed_historical_item_id": r["historical_item_id"],
            })
    print(f"Wrote held-out key for {len(claim_ids)} claims to {output} -- "
          f"do NOT open this until the blind relabeling is complete.")


def cohens_kappa(labels_a: List[str], labels_b: List[str]) -> float:
    """Standard unweighted Cohen's kappa for nominal categories, no scipy
    dependency -- same discipline as the rest of this project's statistics
    (manual implementation, verified against a hand-computable case)."""
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    pe = sum((count_a.get(c, 0) / n) * (count_b.get(c, 0) / n) for c in categories)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_sample = sub.add_parser("sample")
    p_sample.add_argument("--human_export", required=True, help="the original BLIND export (experiment4_validation_human.csv)")
    p_sample.add_argument("--proposed", required=True, help="the proposed classification file (...PROPOSED.csv)")
    p_sample.add_argument("--sample_output", required=True)
    p_sample.add_argument("--key_output", required=True)
    p_sample.add_argument("--n_not_identifiable", type=int, default=None, help="default: all 44")
    p_sample.add_argument("--n_brand", type=int, default=None, help="default: all 4")
    p_sample.add_argument("--n_generic_unverified", type=int, default=50)
    p_sample.add_argument("--n_generic_true", type=int, default=20)
    p_sample.add_argument("--seed", type=int, default=20261019)

    p_compare = sub.add_parser("compare")
    p_compare.add_argument("--relabeled", required=True)
    p_compare.add_argument("--key", required=True)
    p_compare.add_argument("--output", required=True)

    args = parser.parse_args()

    if args.command == "sample":
        proposed_rows = load_csv(args.proposed)
        human_export_rows = load_csv(args.human_export)
        claim_ids = build_sample(proposed_rows, args.n_not_identifiable, args.n_brand,
                                  args.n_generic_unverified, args.n_generic_true, args.seed)
        print(f"Sampled {len(claim_ids)} claims total for independent audit.")
        write_blind_sample(human_export_rows, claim_ids, args.sample_output, args.seed)
        write_key(proposed_rows, claim_ids, args.key_output)
        return

    # compare
    relabeled = load_csv(args.relabeled)
    key = {r["claim_id"]: r for r in load_csv(args.key)}

    missing_label = [r["claim_id"] for r in relabeled if not (r.get("human_classification") or "").strip()]
    if missing_label:
        print(f"INCOMPLETE: {len(missing_label)} claim(s) have no human_classification yet: {missing_label[:10]}")

    paired = []
    for r in relabeled:
        cid = r["claim_id"]
        k = key.get(cid)
        fresh_cls = (r.get("human_classification") or "").strip()
        if k is None or not fresh_cls:
            continue
        paired.append({
            "claim_id": cid, "claim_text": r.get("claim_text", ""),
            "fresh_classification": fresh_cls, "proposed_classification": k["proposed_classification"],
            "agree": fresh_cls == k["proposed_classification"],
            "fresh_semantic_grounded": r.get("semantic_grounded", ""), "proposed_semantic_grounded": k["proposed_semantic_grounded"],
            "fresh_historical_item_id": r.get("historical_item_id", ""), "proposed_historical_item_id": k["proposed_historical_item_id"],
        })

    n = len(paired)
    n_agree = sum(1 for p in paired if p["agree"])
    kappa = cohens_kappa([p["fresh_classification"] for p in paired], [p["proposed_classification"] for p in paired]) if n else None
    disagreements = [p for p in paired if not p["agree"]]

    result = {
        "n_compared": n, "n_agree": n_agree,
        "raw_agreement_rate": (n_agree / n) if n else None,
        "cohens_kappa": kappa,
        "n_disagreements": len(disagreements),
        "disagreements": disagreements,
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Compared {n} claims. Raw agreement: {n_agree}/{n} ({result['raw_agreement_rate']:.3f})." if n else "Nothing to compare.")
    if kappa is not None:
        print(f"Cohen's kappa: {kappa:.3f}")
    print(f"\n{len(disagreements)} disagreement(s):")
    for d in disagreements:
        print(f"  claim_id={d['claim_id']}  fresh={d['fresh_classification']}  proposed={d['proposed_classification']}")
        print(f"    claim_text: {d['claim_text'][:100]}")
    print(f"\nWrote full comparison to {args.output}")


if __name__ == "__main__":
    main()
