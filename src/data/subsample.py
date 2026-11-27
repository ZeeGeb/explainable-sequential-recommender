# file: src/data/subsample.py
"""
Downsamples an already-processed (5-core-filtered) CSV to a smaller, still-
valid dataset, without re-downloading or re-streaming the raw source files.

Streams the input file twice with the stdlib csv module rather than loading
it into a single pandas DataFrame, so memory stays bounded regardless of
the input file's size -- each pass holds only one row at a time:

  Pass 1: scan every row, collecting only the *set* of unique user ids
          (cheap -- a set of short strings, not the rows themselves).
  Pass 2: scan every row again, keeping only rows whose user id was sampled
          in pass 1. This subset is small by construction (proportional to
          n_users, not to the full file), so it's safe to materialize in
          memory as a DataFrame for the five-core re-filter and CSV write.

Randomly samples `--n_users` users, keeping each one's *complete* interaction
history (never truncating mid-sequence), then re-applies an iterative core
filter at `--min_interactions` (default 5, matching preprocess_amazon.py /
preprocess_yelp.py), since removing users can drop some items below that
threshold again.

Be aware of what re-filtering at the full five-core threshold does to a
*random* subsample: the input is already five-core filtered, so most items
sit right at that boundary (not comfortably above it). Randomly keeping only
a small fraction of users means most items' surviving interaction count drops
well below 5 purely by the sampling math, which cascades into losing most of
the sampled users too. For a quick pipeline smoke-test dataset (not your
final experimental corpus -- that should still come from the full, properly
five-core-filtered data), pass a lower --min_interactions (e.g. 2 or 3) and/or
a larger --n_users so enough of the co-occurrence structure survives.

Usage:
    python -m src.data.subsample data/processed/amazon_beauty.csv \
        data/processed/amazon_beauty_small.csv --n_users 50000 --min_interactions 3
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import List, Set

import pandas as pd


def core_filter(df: pd.DataFrame, min_interactions: int) -> pd.DataFrame:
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


def collect_unique_users(input_csv: str, progress_every: int = 2_000_000) -> Set[str]:
    users: Set[str] = set()
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            users.add(row["user_id"])
            if i % progress_every == 0:
                print(f"  scanned {i:,} rows, {len(users):,} unique users so far...")
    return users


def collect_sampled_rows(input_csv: str, sampled_users: Set[str], progress_every: int = 2_000_000) -> List[dict]:
    rows: List[dict] = []
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            if row["user_id"] in sampled_users:
                rows.append(row)
            if i % progress_every == 0:
                print(f"  scanned {i:,} rows, kept {len(rows):,} so far...")
    return rows


def main(input_csv: str, output_csv: str, n_users: int, min_interactions: int, seed: int = 42) -> None:
    print("Pass 1/2: streaming the file once to collect unique user ids (low memory)...")
    all_users = collect_unique_users(input_csv)
    print(f"Found {len(all_users):,} unique users in {input_csv}")

    rng = random.Random(seed)
    sampled_users = set(rng.sample(sorted(all_users), min(n_users, len(all_users))))
    print(f"Sampled {len(sampled_users):,} users")

    print("Pass 2/2: streaming the file again to keep only rows for sampled users...")
    rows = collect_sampled_rows(input_csv, sampled_users)
    print(f"Kept {len(rows):,} rows for the sampled users (before re-filtering)")

    df = pd.DataFrame(rows)
    df = core_filter(df, min_interactions)

    if len(df) == 0:
        raise SystemExit(
            f"Re-filtering at min_interactions={min_interactions} eliminated every sampled row. "
            f"This is the expected result of re-applying a strict core filter to a small random "
            f"subsample of an already-core-filtered file (see the module docstring) -- retry with "
            f"a lower --min_interactions (e.g. 2 or 3) and/or a larger --n_users. Nothing was written "
            f"to {output_csv}."
        )

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Output (min_interactions={min_interactions}): "
          f"{df['user_id'].nunique():,} users, {df['item_id'].nunique():,} items, {len(df):,} interactions")
    if df["user_id"].nunique() < 0.2 * len(sampled_users):
        print(f"NOTE: retained fewer than 20% of the {len(sampled_users):,} sampled users. "
              f"Try a lower --min_interactions and/or a larger --n_users if this is too small to be useful.")
    print(f"Saved to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--n_users", type=int, default=20000)
    parser.add_argument("--min_interactions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.input_csv, args.output_csv, args.n_users, args.min_interactions, args.seed)
