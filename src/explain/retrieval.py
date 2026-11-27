# file: src/explain/retrieval.py
"""
Evidence retrieval stage. Combines three signals into a single passage score,
as described in the methodology:

    R(d) = w_target * sim(d, target_item) + w_history * sim(d, influential_history) + w_quality * Q(d)

`sim` is cosine similarity between dense SentenceTransformer embeddings.
`Q(d)` is a cheap length/content heuristic (longer, more attribute-bearing
passages score slightly higher) standing in for the "evidence quality" term;
a full helpfulness-vote-based quality score would need extra dataset fields
not present in every review corpus, so this keeps the pipeline dataset-agnostic.

Two retrieval modes are supported so the ablation study can isolate the
effect of attribution guidance:
  - `retrieve(target_query, topk=k)`               -> unguided retrieval (target only)
  - `retrieve(target_query, history_query, topk=k)` -> attribution-guided retrieval
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import json
import numpy as np


def _quality_score(text: str) -> float:
    length_score = min(len(text), 400) / 400.0
    attribute_bonus = 0.2 if "metadata:" in text and "review:" in text and len(text.split("review:")[-1].strip()) > 0 else 0.0
    return 0.8 * length_score + attribute_bonus


class EvidenceRetriever:
    def __init__(self, model_name: str, weights: Optional[Dict[str, float]] = None):
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        self.embeddings: Optional[np.ndarray] = None
        self.passages: List[Dict] = []
        self.weights = weights or {"target_sim": 0.5, "history_sim": 0.35, "quality": 0.15}

    def build(self, passages: List[Dict]) -> None:
        import faiss
        texts = [p["text"] for p in passages]
        print(f"Embedding {len(texts)} evidence passages (this can take a while on CPU for a large corpus)...")
        embeddings = self.encoder.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True
        ).astype(np.float32)
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.embeddings = embeddings
        self.passages = passages

    def load(self, index_dir: str) -> None:
        import faiss
        index_path = Path(index_dir)
        self.index = faiss.read_index(str(index_path / "index.faiss"))
        self.passages = []
        with open(index_path / "passages.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                self.passages.append(json.loads(line))

    def _embed(self, text: str) -> np.ndarray:
        return self.encoder.encode([text], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)

    def retrieve(
        self,
        target_query: str,
        history_query: Optional[str] = None,
        topk: int = 5,
        candidate_pool: int = 50,
        exclude: Optional[Set[Tuple[str, str]]] = None,
    ) -> List[Dict]:
        """
        If `history_query` is None, retrieval is unguided (target-only) — this
        is the "retrieval_only" ablation baseline. If provided, the combined
        score R(d) is used — this is the full attribution-guided variant.

        `exclude` drops candidate passages matching given (user_id, item_id)
        pairs before ranking. The evidence corpus is built from the full,
        unsplit processed CSV (see src/data/build_evidence.py), so without
        this a test user's own held-out review of the target item could be
        retrieved as "evidence" for explaining that same recommendation.
        Callers pass the current (user_id, target_item_id) pair being
        explained.
        """
        target_vec = self._embed(target_query)
        scores, idxs = self.index.search(target_vec, min(candidate_pool, len(self.passages)))
        scores, idxs = scores[0], idxs[0]

        if exclude:
            keep = [
                j for j, i in enumerate(idxs)
                if (str(self.passages[int(i)].get("user_id")), str(self.passages[int(i)].get("item_id"))) not in exclude
            ]
            idxs, scores = idxs[keep], scores[keep]

        if history_query is None:
            ranked = sorted(zip(idxs, scores), key=lambda x: -x[1])[:topk]
            results = []
            for i, s in ranked:
                row = dict(self.passages[int(i)])
                row["score"] = float(s)
                results.append(row)
            return results

        history_vec = self._embed(history_query)
        candidate_embeds = np.stack([self.index.reconstruct(int(i)) for i in idxs])
        history_sims = candidate_embeds @ history_vec[0]

        w = self.weights
        combined = []
        for i, target_sim, hist_sim in zip(idxs, scores, history_sims):
            text = self.passages[int(i)]["text"]
            q = _quality_score(text)
            r = w["target_sim"] * target_sim + w["history_sim"] * hist_sim + w["quality"] * q
            combined.append((i, r, target_sim, hist_sim, q))

        combined.sort(key=lambda x: -x[1])
        results = []
        for i, r, target_sim, hist_sim, q in combined[:topk]:
            row = dict(self.passages[int(i)])
            row.update({"score": float(r), "target_sim": float(target_sim), "history_sim": float(hist_sim), "quality": float(q)})
            results.append(row)
        return results
