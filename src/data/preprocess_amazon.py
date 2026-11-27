# file: src/data/preprocess_amazon.py
"""
Amazon Reviews 2023 raw jsonl.gz -> processed, 5-core-filtered CSV.

Runs in memory-bounded passes rather than loading the full review stream
into a dict or DataFrame at once:
  1. Load item metadata into a dict (asin -> title/meta text). Items are far
     fewer than reviews, so this is cheap relative to the review stream.
  2. Determine the five-core keep sets by RE-STREAMING the raw review file
     once per convergence round (typically 2-4 rounds), accumulating only
     Counter objects keyed by user/item id. Memory here scales with the
     number of unique users/items, never with the total interaction count.
  3. Stream the raw reviews one final time, and for every row whose
     (user, item) survived step 2, look up its metadata and write the row
     directly to the output CSV. Nothing from this pass is held in memory
     beyond the current row.

The output CSV's row order does not need to be pre-sorted: every downstream
consumer (src/data/sequence.py's load_sequences) re-sorts by
(user_id, timestamp) on load.
"""

from __future__ import annotations

import csv
import json
import gzip
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Set, Tuple


def load_reviews_gz(path: str):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _join_field(value) -> str:
    """
    Amazon Reviews 2023 metadata stores some fields (e.g. `description`) as a
    list of strings rather than a single string, even when empty (`[]`).
    Calling str() directly on a list produces its Python repr -- literal
    brackets and quotes, e.g. "['some text', 'more text']" -- which then
    leaks verbatim into evidence passages and generation prompts instead of
    being readable text. This normalizes both list and scalar inputs.
    """
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(x) for x in value if x)
    return str(value)


def _load_meta(meta_path: str) -> Dict[str, Dict[str, str]]:
    meta = {}
    for row in load_reviews_gz(meta_path):
        asin = row.get("parent_asin") or row.get("asin")
        if asin is None:
            continue
        meta[asin] = {
            "item_title": row.get("title", ""),
            "item_meta": " ".join(
                [_join_field(row.get("description"))]
                + [str(x) for x in row.get("features", [])]
                + [_join_field(row.get("brand"))]
            ),
        }
    return meta


def _extract_keys(row: dict) -> Optional[Tuple[str, str, float]]:
    """(user_id, item_id, timestamp) if the row is usable, else None. Used
    identically in both passes so five-core counts and the final written
    rows are always consistent with each other."""
    user = row.get("user_id") or row.get("reviewerID")
    item = row.get("parent_asin") or row.get("asin")
    ts = row.get("timestamp")
    if user is None or item is None or ts is None:
        return None
    try:
        ts_numeric = float(ts)
    except (TypeError, ValueError):
        return None
    return user, item, ts_numeric


def _compute_five_core_keep_sets(review_path: str) -> Tuple[Set[str], Set[str]]:
    keep_users: Optional[Set[str]] = None
    keep_items: Optional[Set[str]] = None
    changed = True
    round_n = 0
    while changed:
        round_n += 1
        changed = False
        user_counts: Counter = Counter()
        item_counts: Counter = Counter()
        for i, row in enumerate(load_reviews_gz(review_path), start=1):
            keys = _extract_keys(row)
            if keys is None:
                continue
            user, item, _ = keys
            if keep_users is not None and user not in keep_users:
                continue
            if keep_items is not None and item not in keep_items:
                continue
            user_counts[user] += 1
            item_counts[item] += 1
            if i % 5_000_000 == 0:
                print(f"    round {round_n}: scanned {i:,} raw rows...")

        new_keep_users = {u for u, c in user_counts.items() if c >= 5}
        new_keep_items = {i for i, c in item_counts.items() if c >= 5}

        if new_keep_users != keep_users or new_keep_items != keep_items:
            changed = True
            keep_users, keep_items = new_keep_users, new_keep_items
        print(f"  five-core round {round_n}: {len(keep_users):,} users, {len(keep_items):,} items")

    return keep_users, keep_items


def main(review_path: str, meta_path: str, output_csv: str) -> None:
    print("Pass 1: loading item metadata...")
    meta = _load_meta(meta_path)
    print(f"  {len(meta):,} items with metadata\n")

    print("Pass 2: determining five-core keep sets (re-streams the raw file once per convergence round)...")
    keep_users, keep_items = _compute_five_core_keep_sets(review_path)
    print()

    print("Pass 3: streaming final filtered rows directly to the output CSV...")
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["user_id", "item_id", "timestamp", "rating", "review_text", "item_title", "item_meta"]
    n_written = 0
    with open(output_csv, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(load_reviews_gz(review_path), start=1):
            keys = _extract_keys(row)
            if keys is None:
                continue
            user, item, ts_numeric = keys
            if user not in keep_users or item not in keep_items:
                continue
            m = meta.get(item, {"item_title": "", "item_meta": ""})
            writer.writerow({
                "user_id": user,
                "item_id": item,
                "timestamp": ts_numeric,
                "rating": row.get("rating") or row.get("overall"),
                "review_text": row.get("text", "") or row.get("reviewText", ""),
                "item_title": m["item_title"],
                "item_meta": m["item_meta"],
            })
            n_written += 1
            if i % 2_000_000 == 0:
                print(f"  scanned {i:,} raw rows, kept {n_written:,} so far...")

    print(f"Saved {n_written:,} rows to {output_csv}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python preprocess_amazon.py <reviews.jsonl.gz> <meta.jsonl.gz> <output.csv>")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
