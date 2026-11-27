# file: src/data/preprocess_yelp.py
"""
Converts the raw Yelp Open Dataset (yelp_academic_dataset_review.json,
yelp_academic_dataset_business.json -- both newline-delimited JSON) into the
same processed CSV schema every other dataset in this project uses:
user_id, item_id, timestamp, rating, review_text, item_title, item_meta.

Three phases, all memory-bounded regardless of how large the raw review
file is:

  Phase A (iterative_qualifying_users): finds the FULL 5-core-qualifying
  user/item set by streaming the review file repeatedly, counting only
  (user_id, business_id) pairs -- never materializing review text. Needs as
  many full-file passes as 5-core filtering takes to converge (typically a
  handful), each one cheap: two dict-of-int counters, bounded by the number
  of distinct users/businesses, not by review text size.

  Phase B (optional, only if --max_users is smaller than the qualifying set
  found in Phase A): randomly samples --max_users users FROM THE QUALIFYING
  SET, not from the raw population. Sampling from the raw, pre-filtering
  population would retain only a small fraction of those users after the
  final 5-core re-filter, since random users in a sparse graph rarely share
  enough businesses with each other to survive 5-core filtering together;
  sampling from the already-qualifying, inherently denser pool avoids that.

  Phase C (collect_sampled_records + core_filter): streams the review file
  ONE more time, materializing a full row (with review text) only for the
  Phase B target users, then re-applies the standard iterative 5-core filter
  as a final cleanup (sampling near a density boundary always drops a few
  stragglers below threshold), sorts chronologically per user, and writes
  the CSV.

Usage:
    # cap the final dataset at ~50k users (recommended for the real Yelp
    # Open Dataset -- comparable in scale to amazon_beauty_small.csv)
    python -m src.data.preprocess_yelp \\
        data/raw/yelp/yelp_academic_dataset_review.json \\
        data/raw/yelp/yelp_academic_dataset_business.json \\
        data/processed/yelp_small.csv \\
        --max_users 50000 --seed 42

    # no --max_users: keeps the ENTIRE 5-core-qualifying population (Phase A's
    # full output) -- only sensible for a smaller raw file, since Phase C
    # still materializes review text for every qualifying user.
    python -m src.data.preprocess_yelp \\
        data/raw/yelp/yelp_academic_dataset_review.json \\
        data/raw/yelp/yelp_academic_dataset_business.json \\
        data/processed/yelp.csv
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set

import pandas as pd


def load_jsonl(path: str) -> Iterator[dict]:
    """Skips, rather than crashes on, a line that isn't valid standalone JSON
    (e.g. a review whose text contains a raw, unescaped newline byte).
    Counts and reports skipped lines at the end so a handful of bad records
    can be told apart from a systematic problem such as a truncated file.
    """
    n_bad = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
    if n_bad:
        print(f"  WARNING: skipped {n_bad:,} malformed line(s) in {path} that could not be parsed as JSON.")


def load_business_meta(business_path: str) -> Dict[str, dict]:
    meta = {}
    for row in load_jsonl(business_path):
        bid = row.get("business_id")
        if bid is None:
            continue
        categories = row.get("categories") or ""
        attributes = row.get("attributes") or {}
        attr_str = " ".join(f"{k}: {v}" for k, v in attributes.items()) if isinstance(attributes, dict) else ""
        meta[bid] = {
            "item_title": row.get("name", ""),
            "item_meta": f"categories: {categories}. {attr_str}".strip(),
        }
    return meta


def build_record(row: dict, meta: Dict[str, dict]) -> Optional[dict]:
    user = row.get("user_id")
    item = row.get("business_id")
    date = row.get("date")
    if user is None or item is None or date is None:
        return None
    m = meta.get(item, {"item_title": "", "item_meta": ""})
    return {
        "user_id": user,
        "item_id": item,
        "timestamp": date,
        "rating": row.get("stars"),
        "review_text": row.get("text", ""),
        "item_title": m["item_title"],
        "item_meta": m["item_meta"],
    }


def iterative_qualifying_users(review_path: str, min_interactions: int = 5,
                                progress_every: int = 2_000_000, max_passes: int = 50) -> Set[str]:
    """Phase A -- see module docstring. Counting-only, no review text held at
    any point: bounded by the number of distinct users/businesses, not by
    the file's row count or any row's text length.
    """
    excluded_users: Set[str] = set()
    excluded_items: Set[str] = set()
    for iteration in range(1, max_passes + 1):
        user_counts: Dict[str, int] = {}
        item_counts: Dict[str, int] = {}
        for i, row in enumerate(load_jsonl(review_path), start=1):
            u, it = row.get("user_id"), row.get("business_id")
            if u is None or it is None or u in excluded_users or it in excluded_items:
                continue
            user_counts[u] = user_counts.get(u, 0) + 1
            item_counts[it] = item_counts.get(it, 0) + 1
            if i % progress_every == 0:
                print(f"    [pass {iteration}] scanned {i:,} rows...")

        new_bad_users = {u for u, c in user_counts.items() if c < min_interactions}
        new_bad_items = {it for it, c in item_counts.items() if c < min_interactions}
        print(f"  pass {iteration}: {len(user_counts):,} candidate users, {len(item_counts):,} candidate items "
              f"-- newly excluding {len(new_bad_users):,} users, {len(new_bad_items):,} items")

        if not new_bad_users and not new_bad_items:
            qualifying_users = set(user_counts.keys())
            print(f"Converged after {iteration} pass(es): {len(qualifying_users):,} users and "
                  f"{len(item_counts):,} items satisfy the {min_interactions}-core property.")
            return qualifying_users

        excluded_users |= new_bad_users
        excluded_items |= new_bad_items

    raise RuntimeError(f"5-core filter did not converge within {max_passes} passes -- investigate before proceeding.")


def collect_sampled_records(review_path: str, meta: Dict[str, dict], target_users: Set[str],
                             progress_every: int = 1_000_000) -> List[dict]:
    """Phase C's materialization step -- only called with an already-bounded
    target_users set (either the full qualifying set from Phase A, or a
    sample drawn from it in Phase B), so this is the only place review text
    is ever held, and only for however many rows target_users actually has.
    """
    records: List[dict] = []
    for i, row in enumerate(load_jsonl(review_path), start=1):
        if row.get("user_id") in target_users:
            rec = build_record(row, meta)
            if rec is not None:
                records.append(rec)
        if i % progress_every == 0:
            print(f"  scanned {i:,} review rows, kept {len(records):,} so far...")
    return records


def core_filter(df: pd.DataFrame, min_interactions: int = 5) -> pd.DataFrame:
    changed = True
    while changed:
        changed = False
        user_counts = df["user_id"].value_counts()
        item_counts = df["item_id"].value_counts()

        keep_users = user_counts[user_counts >= min_interactions].index
        keep_items = item_counts[item_counts >= min_interactions].index

        new_df = df[df["user_id"].isin(keep_users) & df["item_id"].isin(keep_items)].copy()
        if len(new_df) != len(df):
            changed = True
            df = new_df
    return df


def main(review_path: str, business_path: str, output_csv: str,
         max_users: Optional[int] = None, seed: int = 42) -> None:
    meta = load_business_meta(business_path)
    print(f"Loaded metadata for {len(meta):,} businesses.")

    print("Phase A: finding the full 5-core-qualifying user/item set "
          "(counting only, no review text -- may take several full-file passes to converge)...")
    qualifying_users = iterative_qualifying_users(review_path, min_interactions=5)

    if max_users is not None and len(qualifying_users) > max_users:
        rng = random.Random(seed)
        target_users = set(rng.sample(sorted(qualifying_users), max_users))
        print(f"Phase B: sampled {len(target_users):,} of {len(qualifying_users):,} "
              f"qualifying users (seed={seed}).")
    else:
        target_users = qualifying_users
        if max_users is not None:
            print(f"Only {len(qualifying_users):,} users satisfy the 5-core property -- using all of them "
                  f"(requested --max_users {max_users:,} was not a binding constraint).")

    print(f"Phase C: streaming again to materialize full rows for the {len(target_users):,} target users...")
    records = collect_sampled_records(review_path, meta, target_users)
    print(f"Kept {len(records):,} rows (before final cleanup re-filter).")

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").astype("int64") // 10**9
    df = df.dropna(subset=["timestamp"]).sort_values(["user_id", "timestamp"])

    df = core_filter(df, min_interactions=5)

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved {len(df):,} rows ({df['user_id'].nunique():,} users, "
          f"{df['item_id'].nunique():,} items) to {output_csv}")
    if max_users is not None and df["user_id"].nunique() < 0.7 * len(target_users):
        print(f"NOTE: the final cleanup re-filter dropped more than 30% of the {len(target_users):,} "
              f"Phase B target users. If this run's final user count is far from your target, rerun "
              f"with a larger --max_users (same --seed keeps the smaller sample as a subset).")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("review_path")
    parser.add_argument("business_path")
    parser.add_argument("output_csv")
    parser.add_argument("--max_users", type=int, default=None,
                         help="if set, cap the final dataset at this many users, sampled from the full "
                              "5-core-qualifying population found in Phase A (not from the raw population). "
                              "Omit to keep the entire qualifying population.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.review_path, args.business_path, args.output_csv, args.max_users, args.seed)
