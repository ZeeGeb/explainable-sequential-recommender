# file: src/eval/ranking.py
"""
Recommendation-accuracy metrics: Recall@k, NDCG@k, MRR@k, HitRate@k, evaluated
under the leave-one-out temporal protocol (methodology, "Evaluation metrics").

Two evaluation protocols are provided:
  - evaluate_next_item(): full-catalog ranking (scores every item), used for
    BERT4Rec and PopularityRecommender, which expose
    `full_sort_scores(seq_ids) -> [B, num_items]`.
  - evaluate_sasrec_sampled(): the original SASRec paper's protocol -- ranks
    the true next item against a small set of randomly sampled negatives
    rather than the full catalog. Ported from the reference implementation's
    evaluate()/evaluate_valid() (https://github.com/pmixer/SASRec.pytorch),
    since the thesis reports SASRec's published-comparable metric rather
    than a locally-invented full-ranking number for it.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.data.sequence import pad_sequence


def recall_ndcg_hit_at_k(rank_list: List[int], target: int, k: int = 10) -> Tuple[float, float, float]:
    topk = rank_list[:k]
    if target in topk:
        rank = topk.index(target) + 1
        return 1.0, 1.0 / math.log2(rank + 1), 1.0
    return 0.0, 0.0, 0.0


def mrr_at_k(rank_list: List[int], target: int, k: int = 10) -> float:
    topk = rank_list[:k]
    if target in topk:
        return 1.0 / (topk.index(target) + 1)
    return 0.0


def evaluate_next_item(
    model,
    train_seq: Dict[str, List[int]],
    test_target: Dict[str, int],
    seq_len: int,
    k: int = 10,
    device: str = "cpu",
) -> Dict[str, float]:
    """
    Full-ranking evaluation: for every test user, scores all items given their
    training-history prefix and ranks against the single held-out target item.
    """
    is_torch_model = hasattr(model, "eval")
    if is_torch_model:
        model.eval()

    recalls, ndcgs, mrrs, hits = [], [], [], []
    with torch.no_grad():
        for uid, target in test_target.items():
            hist = train_seq.get(uid, [])
            if len(hist) == 0:
                continue
            seq = pad_sequence(hist, seq_len)
            seq_t = torch.tensor([seq], dtype=torch.long, device=device)
            scores = model.full_sort_scores(seq_t).squeeze(0)
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            ranked = (np.argsort(-scores) + 1).tolist()  # back to 1-indexed item ids

            rec, ndcg, hit = recall_ndcg_hit_at_k(ranked, target, k)
            rr = mrr_at_k(ranked, target, k)
            recalls.append(rec)
            ndcgs.append(ndcg)
            hits.append(hit)
            mrrs.append(rr)

    return {
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"MRR@{k}": float(np.mean(mrrs)) if mrrs else 0.0,
        f"HitRate@{k}": float(np.mean(hits)) if hits else 0.0,
    }


def evaluate_next_item_per_user(
    model,
    train_seq: Dict[str, List[int]],
    test_target: Dict[str, int],
    seq_len: int,
    k: int = 10,
    device: str = "cpu",
) -> Dict[str, Dict[str, float]]:
    """Same as evaluate_next_item but keeps per-user scores, needed for paired significance tests."""
    if hasattr(model, "eval"):
        model.eval()

    per_user = {}
    with torch.no_grad():
        for uid, target in test_target.items():
            hist = train_seq.get(uid, [])
            if len(hist) == 0:
                continue
            seq = pad_sequence(hist, seq_len)
            seq_t = torch.tensor([seq], dtype=torch.long, device=device)
            scores = model.full_sort_scores(seq_t).squeeze(0)
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()
            ranked = (np.argsort(-scores) + 1).tolist()
            rec, ndcg, hit = recall_ndcg_hit_at_k(ranked, target, k)
            rr = mrr_at_k(ranked, target, k)
            per_user[uid] = {f"Recall@{k}": rec, f"NDCG@{k}": ndcg, f"MRR@{k}": rr, f"HitRate@{k}": hit}
    return per_user


def evaluate_sasrec_sampled(
    model,
    train_seq: Dict[str, List[int]],
    test_target: Dict[str, int],
    seq_len: int,
    device: str = "cpu",
    num_negatives: int = 100,
    max_users: int = 10000,
    seed: int = 42,
    k: int = 10,
) -> Dict[str, float]:
    """
    Faithful port of the SASRec.pytorch reference's evaluate()/evaluate_valid():
    for each test user, ranks the true next item against `num_negatives`
    randomly sampled items the user never interacted with (default 100,
    matching the reference), rather than the full catalog. This is the
    protocol the original SASRec paper's published numbers use. Also caps
    the number of evaluated users at `max_users` (matching the reference's
    own >10,000-user subsampling), since ranking against the full user base
    on every seed is unnecessary for a stable estimate.

    Recall@k and HitRate@k are identical in this single-relevant-item-per-user
    setup (same as evaluate_next_item's full-catalog version) -- both are
    reported since the thesis's evaluation table names both explicitly.
    """
    model.eval()
    rng = random.Random(seed)

    eligible_users = [uid for uid in test_target if len(train_seq.get(uid, [])) >= 1]
    if len(eligible_users) > max_users:
        eligible_users = rng.sample(eligible_users, max_users)

    ndcg_sum, hit_sum, mrr_sum, n = 0.0, 0.0, 0.0, 0

    with torch.no_grad():
        for uid in eligible_users:
            hist = train_seq[uid][-seq_len:]
            true_item = test_target[uid]

            rated = set(hist)
            rated.add(0)
            candidates = [true_item]
            for _ in range(num_negatives):
                t = rng.randint(1, model.num_items)
                while t in rated or t in candidates:
                    t = rng.randint(1, model.num_items)
                candidates.append(t)

            seq = pad_sequence(hist, seq_len)
            seq_t = torch.tensor([seq], dtype=torch.long, device=device)
            item_t = torch.tensor([candidates], dtype=torch.long, device=device)
            scores = model.predict(seq_t, item_t).squeeze(0)
            if isinstance(scores, torch.Tensor):
                scores = scores.cpu().numpy()

            # rank of the true item (always at candidate index 0), 0-indexed
            rank = int((-scores).argsort().argsort()[0])

            n += 1
            if rank < k:
                ndcg_sum += 1.0 / np.log2(rank + 2)
                hit_sum += 1.0
                mrr_sum += 1.0 / (rank + 1)

    return {
        f"Recall@{k}": hit_sum / n if n else 0.0,
        f"NDCG@{k}": ndcg_sum / n if n else 0.0,
        f"MRR@{k}": mrr_sum / n if n else 0.0,
        f"HitRate@{k}": hit_sum / n if n else 0.0,
    }
