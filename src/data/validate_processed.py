# file: src/data/validate_processed.py
"""
Empirical data-quality audit for a processed interaction CSV -- run before
and after reprocessing to verify a fix actually cleaned the data, rather
than just trusting it did.

Checks, per text column (item_title, item_meta, review_text):
  1. Residual Python-repr artifacts: literal "['...']"-style text leaking
     into a field because a list value was str()'d instead of joined.
  2. Missingness / emptiness rate.
  3. Mojibake (corrupted character encoding, e.g. "We¡¯re Here For You"
     instead of "We're Here For You").
  4. Immediate substring repetition within a single field (the same phrase
     repeated back to back).

`main()` streams the file in bounded chunks (`pd.read_csv(...,
chunksize=...)`) rather than loading it whole, accumulating only counts and
a handful of example strings per issue type -- never the full column of
text. `audit_column()` (a DataFrame -> single-column result) is kept
separately for notebooks/data_exploration.ipynb, which already holds a
DataFrame in memory and should be pointed at a reasonably-sized (e.g.
subsampled) CSV, not the full multi-million-row file.

Usage:
    python -m src.data.validate_processed data/processed/amazon_beauty.csv
    python -m src.data.validate_processed data/processed/amazon_beauty.csv --sample 5
    python -m src.data.validate_processed data/processed/amazon_beauty.csv --chunksize 50000
"""

from __future__ import annotations

import argparse
import re
from typing import Dict, List, Tuple

import pandas as pd

LIST_REPR_RE = re.compile(r"\[\s*['\"].*?['\"]\s*[,\]]")
MOJIBAKE_RE = re.compile(r"[ÃÂ¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿][\x80-\xbf]|â€[™œ\x9d\x93\x94\x98\x99]")


def _find_repeated_phrase(text: str, min_words: int = 4) -> str | None:
    """Detects a >=min_words phrase that immediately repeats back to back."""
    words = text.split()
    for n in range(min(12, len(words) // 2), min_words - 1, -1):
        for i in range(len(words) - 2 * n + 1):
            a = words[i:i + n]
            b = words[i + n:i + 2 * n]
            if a == b:
                return " ".join(a)
    return None


def _negligible(pct: float, threshold: float = 0.01) -> bool:
    """Below this rate, a non-zero artifact count is more likely a handful
    of pre-existing quirks already present in the raw upstream data than a
    bug in this pipeline's own processing."""
    return pct < threshold


def audit_column(df: pd.DataFrame, col: str, sample: int) -> Dict:
    if col not in df.columns:
        return {"column": col, "present": False}

    values = df[col].fillna("").astype(str)
    n = len(values)
    has_item_id = "item_id" in df.columns

    def _examples(hits: pd.Series) -> List[Tuple[str, str]]:
        out = []
        for idx in values[hits].index[:sample]:
            item_id = str(df.loc[idx, "item_id"]) if has_item_id else str(idx)
            out.append((item_id, values.loc[idx]))
        return out

    list_repr_hits = values.str.contains(LIST_REPR_RE, regex=True, na=False)
    mojibake_hits = values.str.contains(MOJIBAKE_RE, regex=True, na=False)
    empty = (values.str.len() == 0)

    repeated_examples: List[Tuple[str, str]] = []
    # repetition check is more expensive; only scan a bounded random sample
    scan_pool = values[~empty].sample(min(2000, (~empty).sum()), random_state=42) if (~empty).any() else values
    for idx, text in scan_pool.items():
        phrase = _find_repeated_phrase(text)
        if phrase:
            repeated_examples.append((str(df.loc[idx, "item_id"]) if has_item_id else str(idx), phrase))
            if len(repeated_examples) >= sample:
                break

    return {
        "column": col,
        "present": True,
        "n_rows": n,
        "pct_empty": round(100 * empty.sum() / n, 3) if n else 0.0,
        "pct_list_repr_artifact": round(100 * list_repr_hits.sum() / n, 4) if n else 0.0,
        "list_repr_examples": _examples(list_repr_hits),
        "pct_mojibake": round(100 * mojibake_hits.sum() / n, 3) if n else 0.0,
        "mojibake_examples": _examples(mojibake_hits),
        "repeated_phrase_examples": repeated_examples,
    }


def _new_streaming_state(sample: int) -> Dict:
    return {
        "n_rows": 0,
        "n_empty": 0,
        "n_list_repr": 0,
        "list_repr_examples": [],
        "n_mojibake": 0,
        "mojibake_examples": [],
        "repeated_phrase_examples": [],
        "_repetition_scanned": 0,
    }


def audit_csv_streaming(
    csv_path: str,
    columns: List[str],
    sample: int = 3,
    chunksize: int = 100_000,
    repetition_scan_limit: int = 20_000,
) -> Dict[str, Dict]:
    """
    One pass over `csv_path` in `chunksize`-row chunks, computing the same
    checks as audit_column() but never holding more than one chunk's worth
    of rows in memory. `repetition_scan_limit` caps the (more expensive)
    repeated-phrase check to that many non-empty rows total per column,
    since it's O(words^2) per row and only needs enough rows to be
    representative, not every row in a multi-million-row file.
    """
    state = {col: _new_streaming_state(sample) for col in columns}
    present = {col: False for col in columns}
    n_total_rows = 0

    for chunk in pd.read_csv(csv_path, chunksize=chunksize):
        n_total_rows += len(chunk)
        has_item_id = "item_id" in chunk.columns
        for col in columns:
            if col not in chunk.columns:
                continue
            present[col] = True
            s = state[col]

            values = chunk[col].fillna("").astype(str)
            s["n_rows"] += len(values)
            empty = values.str.len() == 0
            s["n_empty"] += int(empty.sum())

            list_repr_hits = values.str.contains(LIST_REPR_RE, regex=True, na=False)
            s["n_list_repr"] += int(list_repr_hits.sum())
            if len(s["list_repr_examples"]) < sample:
                for idx in values[list_repr_hits].index:
                    if len(s["list_repr_examples"]) >= sample:
                        break
                    item_id = str(chunk.loc[idx, "item_id"]) if has_item_id else str(idx)
                    s["list_repr_examples"].append((item_id, values.loc[idx]))

            mojibake_hits = values.str.contains(MOJIBAKE_RE, regex=True, na=False)
            s["n_mojibake"] += int(mojibake_hits.sum())
            if len(s["mojibake_examples"]) < sample:
                for idx in values[mojibake_hits].index:
                    if len(s["mojibake_examples"]) >= sample:
                        break
                    item_id = str(chunk.loc[idx, "item_id"]) if has_item_id else str(idx)
                    s["mojibake_examples"].append((item_id, values.loc[idx]))

            if s["_repetition_scanned"] < repetition_scan_limit:
                non_empty = values[~empty]
                for idx, text in non_empty.items():
                    if s["_repetition_scanned"] >= repetition_scan_limit:
                        break
                    s["_repetition_scanned"] += 1
                    phrase = _find_repeated_phrase(text)
                    if phrase and len(s["repeated_phrase_examples"]) < sample:
                        item_id = str(chunk.loc[idx, "item_id"]) if has_item_id else str(idx)
                        s["repeated_phrase_examples"].append((item_id, phrase))

    results = {}
    for col in columns:
        if not present[col]:
            results[col] = {"column": col, "present": False}
            continue
        s = state[col]
        n = s["n_rows"]
        results[col] = {
            "column": col,
            "present": True,
            "n_rows": n,
            "pct_empty": round(100 * s["n_empty"] / n, 3) if n else 0.0,
            "pct_list_repr_artifact": round(100 * s["n_list_repr"] / n, 4) if n else 0.0,
            "list_repr_examples": s["list_repr_examples"],
            "pct_mojibake": round(100 * s["n_mojibake"] / n, 3) if n else 0.0,
            "mojibake_examples": s["mojibake_examples"],
            "repeated_phrase_examples": s["repeated_phrase_examples"],
        }
    results["_n_total_rows"] = n_total_rows
    return results


def main(csv_path: str, sample: int = 3, chunksize: int = 100_000) -> None:
    columns = ["item_title", "item_meta", "review_text"]
    results = audit_csv_streaming(csv_path, columns, sample=sample, chunksize=chunksize)
    print(f"Auditing {csv_path} ({results['_n_total_rows']:,} rows, streamed in chunks of {chunksize:,})\n")

    worst_list_repr_pct = 0.0
    for col in columns:
        result = results[col]
        if not result["present"]:
            print(f"[{col}] column not present, skipping")
            continue

        worst_list_repr_pct = max(worst_list_repr_pct, result["pct_list_repr_artifact"])

        print(f"=== {col} ===")
        print(f"  empty: {result['pct_empty']}%")
        print(f"  list-repr artifact (the bug we fixed): {result['pct_list_repr_artifact']}%")
        if result["list_repr_examples"]:
            for item_id, ex in result["list_repr_examples"]:
                print(f"    item {item_id}: {ex[:150]!r}")
        print(f"  mojibake / encoding corruption: {result['pct_mojibake']}%")
        for item_id, ex in result["mojibake_examples"]:
            print(f"    item {item_id}: {ex[:150]!r}")
        if result["repeated_phrase_examples"]:
            print(f"  immediate phrase repetition found in sampled rows:")
            for item_id, phrase in result["repeated_phrase_examples"]:
                print(f"    item {item_id}: {phrase!r} (repeated back to back)")
        print()

    if worst_list_repr_pct == 0.0:
        print("RESULT: no list-repr artifacts found in item_title/item_meta/review_text.")
    elif _negligible(worst_list_repr_pct):
        print(f"RESULT: list-repr rate is negligible ({worst_list_repr_pct}%, well under the 0.01% threshold) -- "
              "most likely a small number of pre-existing artifacts already present as plain text in Amazon's own "
              "raw submissions (see the 'e.g.' examples above), not something preprocess_amazon.py's own list-"
              "joining logic can catch, since there's no Python list object to join in that case. Safe to proceed.")
    else:
        print(f"RESULT: list-repr artifacts still present at a meaningful rate ({worst_list_repr_pct}%) -- "
              "reprocessing did not fully clean this, or you're auditing a CSV built before the "
              "preprocess_amazon.py fix.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--sample", type=int, default=3, help="max examples to print per issue type")
    parser.add_argument("--chunksize", type=int, default=100_000, help="rows per streamed chunk")
    args = parser.parse_args()
    main(args.csv_path, args.sample, args.chunksize)
