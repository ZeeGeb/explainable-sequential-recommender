# file: src/eval/semantic/validate_extraction.py
"""
Computes claim-EXTRACTION precision/recall from a completed
extraction_validation_sample.csv (see create_extraction_validation_sample.py
for the two-pass human workflow this depends on).

  Precision_extract = n_matched / n_automated_claims   (summed across the sample)
  Recall_extract    = n_matched / n_human_claims        (summed across the sample)
  Type accuracy     = n_matched_correct_type / n_matched

This is a SEPARATE validation from validate_judge.py's entailment-accuracy
check -- a judge can be perfectly accurate on the claims it's given and the
system can still fail badly if extraction misses claims in the first place
(the compound-sentence case: a 3-claim sentence where only 1 gets
extracted means the other 2 unsupported claims are never even evaluated).
Both validations are required before the full-dataset semantic metrics can
be treated as more than exploratory.

Usage:
    python -m src.eval.semantic.validate_extraction --sample extraction_validation_sample.csv
"""

from __future__ import annotations

import argparse
import csv
from typing import Dict, List


def load_completed(path: str) -> List[Dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    completed = [r for r in rows if r.get("n_human_claims", "").strip() != ""]
    skipped = len(rows) - len(completed)
    if skipped:
        print(f"NOTE: {skipped} / {len(rows)} rows not yet completed (n_human_claims blank) -- excluded.")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", required=True)
    args = parser.parse_args()

    rows = load_completed(args.sample)
    if not rows:
        raise SystemExit("No completed rows found -- fill in n_human_claims/n_matched/n_matched_correct_type first.")

    n_automated = sum(int(r["n_automated_claims"]) for r in rows)
    n_human = sum(int(r["n_human_claims"]) for r in rows)
    n_matched = sum(int(r["n_matched"]) for r in rows)
    n_matched_correct_type = sum(int(r["n_matched_correct_type"] or 0) for r in rows)

    precision = n_matched / n_automated if n_automated else None
    recall = n_matched / n_human if n_human else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) else None
    type_accuracy = n_matched_correct_type / n_matched if n_matched else None

    print(f"n explanations evaluated: {len(rows)}")
    print(f"n automated claims (total): {n_automated}")
    print(f"n human-identified claims (total): {n_human}")
    print(f"n matched: {n_matched}")
    print()
    print(f"Precision_extract: {precision:.3f}" if precision is not None else "Precision_extract: N/A")
    print(f"Recall_extract:    {recall:.3f}" if recall is not None else "Recall_extract: N/A")
    print(f"F1_extract:        {f1:.3f}" if f1 is not None else "F1_extract: N/A")
    print(f"Claim-type accuracy (of matched claims): {type_accuracy:.3f}" if type_accuracy is not None else "Claim-type accuracy: N/A")

    if recall is not None and recall < 0.8:
        print()
        print("WARNING: recall below 0.8 means a meaningful fraction of real claims (including potentially")
        print("unsupported ones) are never reaching the entailment judge at all. Entailment-judge accuracy alone")
        print("cannot compensate for this -- treat full-dataset semantic metrics as exploratory until this improves.")


if __name__ == "__main__":
    main()
