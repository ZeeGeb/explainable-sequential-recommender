# file: src/eval/semantic/validate_judge.py
"""
Stage 2 of judge validation: once human_label_sample.csv has been filled in
(by one or two annotators), compares the automated judge's verdicts against
the human reference labels. Reports macro-F1, per-class precision/recall, a
confusion matrix, and (with two annotators) inter-rater agreement.

Per the evaluation plan: the full-dataset G_semantic/UPR/etc. numbers should
be treated as exploratory, not confirmatory, until this validation shows the
judge actually agrees with humans at an acceptable rate -- there is no
universal threshold specified here on purpose; report the numbers and let
the thesis discussion interpret them, rather than silently gating on an
arbitrary cutoff.

Usage (one annotator):
    python -m src.eval.semantic.validate_judge --labels human_label_sample.csv

Usage (two annotators, for inter-rater agreement too):
    python -m src.eval.semantic.validate_judge --labels rater_a.csv --labels2 rater_b.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from typing import Dict, List, Tuple

LABELS = ["supported", "contradicted", "insufficient", "unverifiable"]


def load_labeled(path: str) -> List[Dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    labeled = [r for r in rows if r.get("human_label", "").strip()]
    skipped = len(rows) - len(labeled)
    if skipped:
        print(f"NOTE: {skipped} / {len(rows)} rows in {path} have no human_label yet -- excluded.")
    return labeled


def confusion_matrix(y_true: List[str], y_pred: List[str]) -> Dict[str, Dict[str, int]]:
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        if t in cm and p in cm[t]:
            cm[t][p] += 1
    return cm


def precision_recall_f1(y_true: List[str], y_pred: List[str]) -> Dict[str, Dict[str, float]]:
    out = {}
    for label in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) else None
        out[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(1 for t in y_true if t == label)}
    return out


def macro_f1(per_class: Dict[str, Dict[str, float]]) -> float:
    f1s = [m["f1"] for m in per_class.values() if m["f1"] is not None]
    return sum(f1s) / len(f1s) if f1s else 0.0


def cohens_kappa(y1: List[str], y2: List[str]) -> float:
    n = len(y1)
    if n == 0:
        return 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    count1 = Counter(y1)
    count2 = Counter(y2)
    pe = sum((count1.get(l, 0) / n) * (count2.get(l, 0) / n) for l in LABELS)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="CSV with human_label filled in (judge vs this rater)")
    parser.add_argument("--labels2", default=None, help="optional second rater's CSV, same rows, for inter-rater agreement")
    parser.add_argument("--adjudicate", default=None, help="with --labels2, also write a merged adjudicated CSV to this path (agreements auto-filled, disagreements left blank for manual resolution)")
    args = parser.parse_args()

    rows = load_labeled(args.labels)
    y_true = [r["human_label"].strip().lower() for r in rows]
    y_pred = [r["judge_verdict"].strip().lower() for r in rows]

    print(f"n labeled: {len(rows)}")
    print()
    print("=== Judge vs human: per-class precision/recall/F1 ===")
    pr = precision_recall_f1(y_true, y_pred)
    for label, m in pr.items():
        p = f"{m['precision']:.3f}" if m["precision"] is not None else "N/A"
        r = f"{m['recall']:.3f}" if m["recall"] is not None else "N/A"
        f1 = f"{m['f1']:.3f}" if m["f1"] is not None else "N/A"
        print(f"  {label:14s} precision={p} recall={r} f1={f1} (n_human={m['support']})")
    print(f"  macro-F1: {macro_f1(pr):.3f}")
    print()
    print("=== Confusion matrix (rows=human, cols=judge) ===")
    cm = confusion_matrix(y_true, y_pred)
    print(" " * 16 + " ".join(f"{l[:10]:>11s}" for l in LABELS))
    for t in LABELS:
        print(f"{t:16s}" + " ".join(f"{cm[t][p]:11d}" for p in LABELS))
    print()
    print(f"Raw agreement (judge vs human): {sum(1 for a,b in zip(y_true,y_pred) if a==b)/len(y_true):.3f}")
    print(f"Cohen's kappa (judge vs human): {cohens_kappa(y_true, y_pred):.3f}")

    if args.labels2:
        rows2 = load_labeled(args.labels2)
        key1 = {(r["model"], r["variant"], r["version"], r["user_id"], r["claim_text"]): r["human_label"].strip().lower() for r in rows}
        key2 = {(r["model"], r["variant"], r["version"], r["user_id"], r["claim_text"]): r["human_label"].strip().lower() for r in rows2}
        common = sorted(set(key1) & set(key2))
        if not common:
            print("\nWARNING: no overlapping rows found between --labels and --labels2 -- can't compute inter-rater agreement.")
        else:
            y1 = [key1[k] for k in common]
            y2 = [key2[k] for k in common]
            print()
            print(f"=== Inter-rater agreement (n={len(common)} common rows) ===")
            print(f"Raw agreement: {sum(1 for a,b in zip(y1,y2) if a==b)/len(y1):.3f}")
            print(f"Cohen's kappa: {cohens_kappa(y1, y2):.3f}")

            if args.adjudicate:
                write_adjudicated(args.labels, args.labels2, args.adjudicate)


def write_adjudicated(path1: str, path2: str, output: str) -> None:
    """Merges two raters' labels: where they agree, that label is filled in
    directly (no further work needed); where they disagree, human_label is
    left BLANK with a note naming both raters' answers, for a human to
    resolve by adjudication before this file is used as the final reference
    set -- disagreements must be resolved, not silently averaged or defaulted
    to one rater.
    """
    with open(path1) as f:
        rows1 = list(csv.DictReader(f))
    with open(path2) as f:
        rows2 = {(r["model"], r["variant"], r["version"], r["user_id"], r["claim_text"]): r for r in csv.DictReader(f)}

    fieldnames = list(rows1[0].keys())
    n_agree, n_disagree, n_missing = 0, 0, 0
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r1 in rows1:
            key = (r1["model"], r1["variant"], r1["version"], r1["user_id"], r1["claim_text"])
            r2 = rows2.get(key)
            out = dict(r1)
            l1 = r1.get("human_label", "").strip().lower()
            l2 = r2.get("human_label", "").strip().lower() if r2 else ""
            if not r2 or not l2:
                n_missing += 1
                out["human_notes"] = (out.get("human_notes") or "") + " [rater 2 label missing]"
            elif l1 == l2:
                n_agree += 1
                out["human_label"] = l1
            else:
                n_disagree += 1
                out["human_label"] = ""
                out["human_notes"] = f"DISAGREEMENT: rater1={l1}, rater2={l2} -- needs manual adjudication"
            writer.writerow(out)

    print(f"\nWrote adjudicated file to {output}: {n_agree} agreed (auto-filled), "
          f"{n_disagree} disagreed (left blank, needs manual resolution), {n_missing} missing rater-2 label.")


if __name__ == "__main__":
    main()
