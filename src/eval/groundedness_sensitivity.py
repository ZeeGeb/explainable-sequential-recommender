# file: src/eval/groundedness_sensitivity.py
"""
Groundedness threshold sensitivity analysis -- addresses the examiner
question "why 0.4?" for clause_groundedness()'s overlap_threshold.

Recomputes groundedness at several candidate thresholds against already-saved
explanation records (no regeneration needed) and reports whether the
COMPARATIVE conclusions (which variant/model ranks highest) are stable across
that range. This is NOT a substitute for validating the threshold itself --
that needs human-labeled supported/unsupported clauses (see the human
evaluation task) -- it only checks whether the paper's comparative claims are
an artifact of the specific 0.4 cutoff or hold up across a reasonable range.

Requires records saved by a generate_explanations.py run from after
evidence_texts_for_eval was added to each record (older result files saved
only "prompt", not the exact evidence list used for grounding, and cannot be
rescored by this tool).

Usage:
    python -m src.eval.groundedness_sensitivity \\
        --files results/A/explanations_retrieval_only.json results/A/explanations_attribution_retrieval.json \\
        --labels retrieval_only attribution_retrieval \\
        --thresholds 0.2 0.3 0.4 0.5 0.6
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

from src.eval.groundedness import clause_groundedness


def sensitivity(files: List[str], labels: List[str], thresholds: List[float]) -> Dict:
    result = {}
    for label, path in zip(labels, files):
        with open(path) as f:
            records = json.load(f)
        if records and "evidence_texts_for_eval" not in records[0]:
            raise ValueError(
                f"{path} has no 'evidence_texts_for_eval' field -- it predates this check "
                "and cannot be rescored post-hoc; rerun generate_explanations.py to get it."
            )
        per_threshold = {}
        for t in thresholds:
            scores = [
                clause_groundedness(r["explanation"], r["evidence_texts_for_eval"], overlap_threshold=t)["groundedness"]
                for r in records
            ]
            per_threshold[t] = sum(scores) / len(scores) if scores else 0.0
        result[label] = per_threshold
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5, 0.6])
    args = parser.parse_args()

    result = sensitivity(args.files, args.labels, args.thresholds)

    header = "threshold".ljust(12) + "".join(label.ljust(24) for label in args.labels)
    print(header)
    for t in args.thresholds:
        row = f"{t:<12}" + "".join(f"{result[label][t]:<24.4f}" for label in args.labels)
        print(row)

    # whether the RANKING of labels (not the absolute values) changes across thresholds
    rankings = {t: sorted(args.labels, key=lambda l: -result[l][t]) for t in args.thresholds}
    stable = len(set(tuple(r) for r in rankings.values())) == 1
    print()
    print("Ranking stable across all thresholds tested:" , stable)
    if not stable:
        print("Rankings by threshold:", json.dumps({str(t): r for t, r in rankings.items()}, indent=2))


if __name__ == "__main__":
    main()
