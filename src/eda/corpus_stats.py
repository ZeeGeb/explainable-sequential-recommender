# file: src/eda/corpus_stats.py
"""
Streaming, memory-bounded statistics for the CRISP-DM "Data Understanding"
phase (thesis methodology section 3.4 / "Exploratory Data Analysis"). Used by
notebooks/data_exploration.ipynb.

Computes scale, sparsity, temporal coverage, rating distribution, review-
length distribution, and metadata completeness directly from the RAW
downloaded files -- before any five-core filtering or schema normalisation --
so the notebook can show the sparsity problem that section 3.5.2's five-core
filter is meant to solve, rather than only ever looking at already-filtered
data. The same functions also run on the processed (post-filter) CSV so the
notebook can report a clean before/after comparison.

Per-entity interaction counts are kept exactly (one integer per user/item id
is cheap). Per-review word counts and timestamps are reservoir-style random-
sampled at `sample_rate` so the notebook stays safe to run on a memory-
constrained instance even against a multi-million-row raw file -- a few
percent of reviews is more than enough to estimate a distribution's shape.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.preprocess_amazon import load_reviews_gz
from src.data.preprocess_yelp import load_jsonl


@dataclass
class CorpusStats:
    label: str
    n_interactions: int = 0
    n_users: int = 0
    n_items: int = 0
    user_counts: Counter = field(default_factory=Counter)
    item_counts: Counter = field(default_factory=Counter)
    rating_counts: Counter = field(default_factory=Counter)
    review_word_counts: List[int] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)  # unix seconds, sampled
    n_missing_review: int = 0
    n_meta_total: int = 0
    n_meta_with_title: int = 0
    n_meta_with_description: int = 0
    n_meta_with_attributes: int = 0
    n_meta_with_brand_or_category: int = 0


def _word_count(text: Optional[str]) -> int:
    if not text:
        return 0
    return len(str(text).split())


def compute_amazon_raw_stats(
    reviews_gz_path: str,
    meta_gz_path: str,
    sample_rate: float = 0.05,
    seed: int = 42,
    max_rows: Optional[int] = None,
    label: str = "Amazon Beauty (raw)",
) -> CorpusStats:
    rng = random.Random(seed)
    stats = CorpusStats(label=label)

    for row in load_reviews_gz(reviews_gz_path):
        if max_rows is not None and stats.n_interactions >= max_rows:
            break
        user = row.get("user_id") or row.get("reviewerID")
        item = row.get("parent_asin") or row.get("asin")
        if user is None or item is None:
            continue
        stats.n_interactions += 1
        stats.user_counts[user] += 1
        stats.item_counts[item] += 1

        rating = row.get("rating") if row.get("rating") is not None else row.get("overall")
        if rating is not None:
            stats.rating_counts[round(float(rating))] += 1

        text = row.get("text") or row.get("reviewText")
        if not text:
            stats.n_missing_review += 1
        elif rng.random() < sample_rate:
            stats.review_word_counts.append(_word_count(text))

        ts = row.get("timestamp")
        if ts is not None and rng.random() < sample_rate:
            try:
                stats.timestamps.append(float(ts) / 1000.0)  # Amazon 2023: ms since epoch
            except (TypeError, ValueError):
                pass

    for row in load_reviews_gz(meta_gz_path):
        stats.n_meta_total += 1
        if row.get("title"):
            stats.n_meta_with_title += 1
        if row.get("description"):
            stats.n_meta_with_description += 1
        if row.get("features"):
            stats.n_meta_with_attributes += 1
        if row.get("store") or row.get("brand"):
            stats.n_meta_with_brand_or_category += 1

    stats.n_users = len(stats.user_counts)
    stats.n_items = len(stats.item_counts)
    return stats


def compute_yelp_raw_stats(
    review_json_path: str,
    business_json_path: str,
    sample_rate: float = 0.05,
    seed: int = 42,
    max_rows: Optional[int] = None,
    label: str = "Yelp (raw)",
) -> CorpusStats:
    rng = random.Random(seed)
    stats = CorpusStats(label=label)

    for row in load_jsonl(review_json_path):
        if max_rows is not None and stats.n_interactions >= max_rows:
            break
        user = row.get("user_id")
        item = row.get("business_id")
        if user is None or item is None:
            continue
        stats.n_interactions += 1
        stats.user_counts[user] += 1
        stats.item_counts[item] += 1

        stars = row.get("stars")
        if stars is not None:
            stats.rating_counts[round(float(stars))] += 1

        text = row.get("text")
        if not text:
            stats.n_missing_review += 1
        elif rng.random() < sample_rate:
            stats.review_word_counts.append(_word_count(text))

        date = row.get("date")
        if date is not None and rng.random() < sample_rate:
            try:
                stats.timestamps.append(pd.Timestamp(date).timestamp())
            except (TypeError, ValueError):
                pass

    for row in load_jsonl(business_json_path):
        stats.n_meta_total += 1
        if row.get("name"):
            stats.n_meta_with_title += 1
        if row.get("categories"):
            stats.n_meta_with_brand_or_category += 1
        if row.get("attributes"):
            stats.n_meta_with_attributes += 1
        # Yelp businesses have no free-text "description" field, unlike Amazon items.

    stats.n_users = len(stats.user_counts)
    stats.n_items = len(stats.item_counts)
    return stats


def compute_processed_stats(df: pd.DataFrame, label: str) -> CorpusStats:
    """Same CorpusStats shape as the raw-stream functions, computed from an already 5-core-filtered DataFrame."""
    stats = CorpusStats(label=label)
    stats.n_interactions = len(df)
    stats.user_counts = Counter(df["user_id"].value_counts().to_dict())
    stats.item_counts = Counter(df["item_id"].value_counts().to_dict())
    stats.n_users = len(stats.user_counts)
    stats.n_items = len(stats.item_counts)

    review_text = df["review_text"].fillna("").astype(str)
    stats.n_missing_review = int((review_text.str.len() == 0).sum())
    stats.review_word_counts = review_text.str.split().map(len).tolist()

    if "rating" in df.columns:
        stats.rating_counts = Counter(df["rating"].dropna().round().astype(int).value_counts().to_dict())
    if "timestamp" in df.columns:
        stats.timestamps = pd.to_numeric(df["timestamp"], errors="coerce").dropna().tolist()

    return stats


# --- analysis helpers shared across datasets and before/after states ---

def gini_coefficient(counts: Counter) -> float:
    """
    Gini coefficient of an interaction-count distribution: 0 = every user/item
    has an identical number of interactions, towards (n-1)/n = maximally
    concentrated (one entity holds virtually all interactions).
    """
    values = sorted(counts.values())
    n = len(values)
    if n == 0:
        return 0.0
    total = sum(values)
    if total == 0:
        return 0.0
    weighted_sum = sum((i + 1) * v for i, v in enumerate(values))
    return (2 * weighted_sum) / (n * total) - (n + 1) / n


def interaction_count_summary(counts: Counter, sparsity_threshold: int = 5) -> Dict[str, float]:
    values = np.array(list(counts.values()))
    if len(values) == 0:
        return {}
    return {
        "n_entities": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p99": float(np.percentile(values, 99)),
        "max": int(values.max()),
        f"pct_below_{sparsity_threshold}": float((values < sparsity_threshold).mean() * 100),
    }


def summary_row(stats: CorpusStats) -> Dict[str, object]:
    density = (stats.n_interactions / (stats.n_users * stats.n_items)) if stats.n_users and stats.n_items else 0.0
    review_wc = np.array(stats.review_word_counts) if stats.review_word_counts else np.array([0])
    return {
        "dataset": stats.label,
        "interactions": stats.n_interactions,
        "users": stats.n_users,
        "items": stats.n_items,
        "density_%": round(density * 100, 5),
        "avg_interactions_per_user": round(stats.n_interactions / stats.n_users, 2) if stats.n_users else 0,
        "avg_interactions_per_item": round(stats.n_interactions / stats.n_items, 2) if stats.n_items else 0,
        "median_review_words": int(np.median(review_wc)),
        "pct_missing_review": round(100 * stats.n_missing_review / stats.n_interactions, 2) if stats.n_interactions else 0,
    }
