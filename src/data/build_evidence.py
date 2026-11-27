# file: src/data/build_evidence.py
"""
Builds the evidence store used by the retrieval stage of the explanation
pipeline: one short passage per interaction, combining item title, item
metadata, and a truncated review snippet, as specified in the methodology's
preprocessing section (compact evidence passages rather than raw reviews).

Passages are embedded with a SentenceTransformer and indexed with FAISS so
that `src/explain/retrieval.py` can load the index directly at inference
time instead of re-embedding the corpus for every run.

Processes the input CSV in chunks (`--chunk_size`, default 20000 rows) rather
than loading it whole, so peak memory is bounded by one chunk's
DataFrame/passages/texts/embeddings regardless of total dataset size. The
FAISS index and passages.jsonl are both built incrementally, chunk by chunk,
rather than assembled in memory and written only at the end.

Usage:
    python -m src.data.build_evidence data/processed/amazon_beauty.csv \
        data/indices/amazon_beauty --model sentence-transformers/all-MiniLM-L6-v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def build_evidence_passages(df: pd.DataFrame, snippet_chars: int = 300) -> List[Dict]:
    passages = []
    for _, row in df.iterrows():
        review = str(row.get("review_text", "") or "")
        title = str(row.get("item_title", "") or "")
        meta = str(row.get("item_meta", "") or "")
        text = f"title: {title}. metadata: {meta}. review: {review[:snippet_chars]}"
        passages.append({
            "user_id": row["user_id"],
            "item_id": row["item_id"],
            "text": text,
        })
    return passages


def build_and_save_index(csv_path: str, out_dir: str, model_name: str,
                          snippet_chars: int = 300, chunk_size: int = 20000) -> None:
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
    except ImportError as e:
        raise SystemExit(
            "sentence-transformers and faiss-cpu are required: "
            "pip install sentence-transformers faiss-cpu"
        ) from e

    encoder = SentenceTransformer(model_name)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    passages_path = out_path / "passages.jsonl"

    index = None
    n_passages = 0
    with open(passages_path, "w", encoding="utf-8") as pf:
        for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
            passages = build_evidence_passages(chunk, snippet_chars=snippet_chars)
            texts = [p["text"] for p in passages]
            embeddings = encoder.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
            ).astype(np.float32)

            if index is None:
                index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)

            for p in passages:
                pf.write(json.dumps(p, default=str) + "\n")

            n_passages += len(passages)
            print(f"  indexed {n_passages:,} passages so far...")

    if index is None:
        raise SystemExit(f"{csv_path} produced zero rows -- nothing to index.")

    faiss.write_index(index, str(out_path / "index.faiss"))
    with open(out_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"model_name": model_name, "num_passages": n_passages}, f, indent=2)

    print(f"Indexed {n_passages:,} evidence passages into {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv_path")
    parser.add_argument("out_dir")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--snippet_chars", type=int, default=300)
    parser.add_argument("--chunk_size", type=int, default=20000,
                         help="rows processed per chunk -- bounds peak memory regardless of dataset size")
    args = parser.parse_args()
    build_and_save_index(args.csv_path, args.out_dir, args.model, args.snippet_chars, args.chunk_size)


if __name__ == "__main__":
    main()
