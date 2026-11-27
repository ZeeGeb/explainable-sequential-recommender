# file: src/data/download.py
"""
Dataset acquisition for the thesis experiment.

Amazon Reviews 2023 (McAuley Lab) is hosted on the Hugging Face Hub and can be
downloaded programmatically through the `datasets` library. This script pulls
the review and metadata configs for a single category (default: Beauty and
Personal Care) and writes them to local gzip-JSONL files with a schema that
`src/data/preprocess_amazon.py` already expects:

    reviews: user_id, parent_asin, timestamp, text
    meta:    parent_asin, title, description, features, brand

The Yelp Open Dataset cannot be fetched this way: Yelp requires accepting
their dataset terms through a web form before a download link is issued, so
there is no stable, unauthenticated URL to script against. Run this file with
the `yelp-instructions` subcommand for the manual steps.

Usage:
    python -m src.data.download amazon --category Beauty_and_Personal_Care \
        --out_dir data/raw/amazon_beauty

    python -m src.data.download amazon --category Beauty_and_Personal_Care \
        --out_dir data/raw/amazon_beauty --max_rows 200000

    python -m src.data.download yelp-instructions
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


HF_DATASET = "McAuley-Lab/Amazon-Reviews-2023"


def download_amazon_category(category: str, out_dir: str, max_rows: int | None = None) -> None:
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit(
            "The `datasets` package is required to download Amazon Reviews 2023. "
            "Install it with: pip install datasets huggingface_hub"
        ) from e

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    reviews_path = out_path / "reviews.jsonl.gz"
    meta_path = out_path / "meta.jsonl.gz"

    print(f"Downloading review split for category '{category}' from {HF_DATASET} ...")
    review_ds = load_dataset(
        HF_DATASET, f"raw_review_{category}", trust_remote_code=True, split="full"
    )
    print(f"Downloading metadata split for category '{category}' from {HF_DATASET} ...")
    meta_ds = load_dataset(
        HF_DATASET, f"raw_meta_{category}", trust_remote_code=True, split="full"
    )

    print(f"Writing reviews to {reviews_path} ...")
    with gzip.open(reviews_path, "wt", encoding="utf-8") as f:
        for i, row in enumerate(review_ds):
            if max_rows is not None and i >= max_rows:
                break
            record = {
                "user_id": row.get("user_id"),
                "parent_asin": row.get("parent_asin") or row.get("asin"),
                "timestamp": row.get("timestamp"),
                "text": row.get("text"),
            }
            f.write(json.dumps(record) + "\n")

    print(f"Writing metadata to {meta_path} ...")
    with gzip.open(meta_path, "wt", encoding="utf-8") as f:
        for row in meta_ds:
            record = {
                "parent_asin": row.get("parent_asin") or row.get("asin"),
                "title": row.get("title"),
                "description": row.get("description"),
                "features": row.get("features"),
                "brand": row.get("store") or row.get("brand"),
            }
            f.write(json.dumps(record) + "\n")

    print("Done. Next step:")
    print(
        f"  python -m src.data.preprocess_amazon {reviews_path} {meta_path} "
        f"data/processed/amazon_beauty.csv"
    )


YELP_INSTRUCTIONS = """
Yelp Open Dataset cannot be downloaded via script: Yelp gates the archive
behind a click-through terms-of-use form, so there is no stable public URL.

Manual steps:
  1. Go to https://www.yelp.com/dataset and accept the dataset terms.
  2. Download the archive (yelp_dataset.tar / .tgz).
  3. Extract it and locate these two files:
       yelp_academic_dataset_review.json
       yelp_academic_dataset_business.json
  4. Place both files under: data/raw/yelp/
  5. Run the preprocessing script:
       python -m src.data.preprocess_yelp \\
           data/raw/yelp/yelp_academic_dataset_review.json \\
           data/raw/yelp/yelp_academic_dataset_business.json \\
           data/processed/yelp.csv

The Yelp files are large newline-delimited JSON (not gzipped); preprocess_yelp.py
streams them line by line so the whole file never needs to fit in memory.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    amazon_p = sub.add_parser("amazon", help="Download an Amazon Reviews 2023 category")
    amazon_p.add_argument("--category", default="Beauty_and_Personal_Care")
    amazon_p.add_argument("--out_dir", default="data/raw/amazon_beauty")
    amazon_p.add_argument(
        "--max_rows", type=int, default=None,
        help="Optional cap on number of reviews written, useful for a fast dev subset",
    )

    sub.add_parser("yelp-instructions", help="Print manual Yelp download instructions")

    args = parser.parse_args()

    if args.command == "amazon":
        download_amazon_category(args.category, args.out_dir, args.max_rows)
    elif args.command == "yelp-instructions":
        print(YELP_INSTRUCTIONS)


if __name__ == "__main__":
    main()
