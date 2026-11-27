# file: src/data/sequence.py
"""
Shared sequence-building utilities used by every backbone (SASRec, BERT4Rec,
Popularity) and by the explanation pipeline. Keeping this logic in one place
guarantees that the recommender, the attribution module, and the evaluation
code all index items and pad sequences identically.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset


def load_sequences(csv_path: str) -> pd.DataFrame:
    """
    Expected columns: user_id, item_id, timestamp, review_text, item_title, item_meta
    One row per interaction, already core-filtered by a preprocess_* script.
    """
    df = pd.read_csv(csv_path, low_memory=False)
    required = {"user_id", "item_id", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    # A broken CSV quote can shift a field into the wrong column and null out
    # user_id/item_id/timestamp; drop those rows rather than let vocab/
    # sequence building fail or silently corrupt a user's sequence on them.
    n_before = len(df)
    df = df.dropna(subset=["user_id", "item_id", "timestamp"])
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"WARNING: dropped {n_dropped} row(s) from {csv_path} with a null user_id/item_id/timestamp.")
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return df


def build_vocab(df: pd.DataFrame) -> Dict[str, int]:
    item_ids = sorted(df["item_id"].unique().tolist())
    # index 0 is reserved for padding; for BERT4Rec, len(vocab)+1 is the mask token
    return {item_id: idx + 1 for idx, item_id in enumerate(item_ids)}


def build_user_sequences(df: pd.DataFrame, item2idx: Dict[str, int], seq_len: int) -> Dict[str, List[int]]:
    user_seqs: Dict[str, List[int]] = {}
    for uid, group in df.groupby("user_id"):
        seq = [item2idx[i] for i in group["item_id"].tolist() if i in item2idx]
        user_seqs[uid] = seq[-seq_len:]
    return user_seqs


def temporal_split(
    user_seqs: Dict[str, List[int]]
) -> Tuple[Dict[str, List[int]], Dict[str, int], Dict[str, int]]:
    """
    Leave-one-out, ordered by time (sequences are already chronological):
      train_seq uses all but the last 2 items
      valid_target is the second-to-last item
      test_target is the last item
    Users with fewer than 3 interactions are dropped, since there is no way
    to form a train/valid/test split without leaking the target into history.
    """
    train, valid, test = {}, {}, {}
    for uid, seq in user_seqs.items():
        if len(seq) < 3:
            continue
        train[uid] = seq[:-2]
        valid[uid] = seq[-2]
        test[uid] = seq[-1]
    return train, valid, test


def pad_sequence(seq: List[int], seq_len: int) -> List[int]:
    seq = seq[-seq_len:]
    return [0] * (seq_len - len(seq)) + seq


class NextItemDataset(Dataset):
    """
    Causal next-item prediction samples for SASRec-style training.

    Stores the full per-user sequence once, plus a lightweight (user, t)
    index for every training position; each prefix `seq[:t]` is sliced lazily
    in __getitem__ instead of being precomputed and stored for every t (which
    would use O(seq_len^2) memory per user instead of O(seq_len)).
    """

    def __init__(self, train_seq: Dict[str, List[int]], num_items: int, seq_len: int, num_neg: int = 1):
        self.sequences: Dict[str, List[int]] = {}
        self.index: List[Tuple[str, int]] = []
        self.num_items = num_items
        self.seq_len = seq_len
        self.num_neg = num_neg
        for uid, seq in train_seq.items():
            if len(seq) < 2:
                continue
            self.sequences[uid] = seq
            for t in range(1, len(seq)):
                self.index.append((uid, t))

    def __len__(self) -> int:
        return len(self.index)

    def _neg_samples(self, pos: int) -> List[int]:
        """Samples `num_neg` random items distinct from `pos`. The encoder
        forward pass is shared across negatives within a batch, so raising
        num_neg strengthens the training signal at the cost of only a few
        extra embedding lookups, not extra forward passes."""
        negs = []
        for _ in range(self.num_neg):
            neg = random.randint(1, self.num_items)
            while neg == pos:
                neg = random.randint(1, self.num_items)
            negs.append(neg)
        return negs

    def __getitem__(self, idx: int):
        uid, t = self.index[idx]
        seq = self.sequences[uid]
        hist, pos = seq[:t], seq[t]
        padded = pad_sequence(hist, self.seq_len)
        negs = self._neg_samples(pos)
        return {
            "user_id": uid,
            "seq": torch.tensor(padded, dtype=torch.long),
            "pos": torch.tensor(pos, dtype=torch.long),
            "neg": torch.tensor(negs, dtype=torch.long),  # shape [num_neg]
        }


class SASRecPaperDataset(Dataset):
    """
    Port of the SASRec.pytorch reference's per-user training sample
    construction (utils.py's `sample()`): builds one (seq, pos, neg) triple
    per user covering the whole right-aligned, padded training sequence at
    once, predicting item t+1 from item t at every valid position in a
    single forward pass. Negative sampling excludes every item in the
    user's full training history, not just the current step's positive
    target, matching the reference.

    Unlike the reference's background-process WarpSampler feeding an
    infinite queue, this is a standard indexable Dataset (one epoch = one
    shuffled pass over eligible users), so it plugs into a normal DataLoader
    without multiprocessing queues.
    """

    def __init__(self, train_seq: Dict[str, List[int]], num_items: int, seq_len: int):
        self.users = [uid for uid, seq in train_seq.items() if len(seq) >= 2]
        self.train_seq = train_seq
        self.num_items = num_items
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.users)

    def _neg_sample(self, excluded: set) -> int:
        neg = random.randint(1, self.num_items)
        while neg in excluded:
            neg = random.randint(1, self.num_items)
        return neg

    def __getitem__(self, idx: int):
        uid = self.users[idx]
        full_seq = self.train_seq[uid]

        seq = [0] * self.seq_len
        pos = [0] * self.seq_len
        neg = [0] * self.seq_len

        excluded = set(full_seq)
        nxt = full_seq[-1]
        write_idx = self.seq_len - 1
        for item in reversed(full_seq[:-1]):
            seq[write_idx] = item
            pos[write_idx] = nxt
            neg[write_idx] = self._neg_sample(excluded)
            nxt = item
            write_idx -= 1
            if write_idx == -1:
                break

        return {
            "seq": torch.tensor(seq, dtype=torch.long),
            "pos": torch.tensor(pos, dtype=torch.long),
            "neg": torch.tensor(neg, dtype=torch.long),
        }


class MaskedSeqDataset(Dataset):
    """
    Cloze-style masked samples for BERT4Rec training. Each training example
    masks a random subset of positions in the (padded) full sequence and asks
    the model to recover the original item at each masked position.
    """

    def __init__(self, train_seq: Dict[str, List[int]], num_items: int, seq_len: int, mask_prob: float = 0.2):
        self.sequences = [pad_sequence(seq, seq_len) for seq in train_seq.values() if len(seq) >= 2]
        self.num_items = num_items
        self.seq_len = seq_len
        self.mask_prob = mask_prob
        self.mask_token = num_items + 1

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        seq = list(self.sequences[idx])
        labels = [0] * self.seq_len
        for i in range(self.seq_len):
            if seq[i] == 0:
                continue
            if random.random() < self.mask_prob:
                labels[i] = seq[i]
                seq[i] = self.mask_token
        # guarantee at least one masked position so the loss is well defined
        if all(l == 0 for l in labels):
            non_pad = [i for i, v in enumerate(seq) if v != 0]
            if non_pad:
                i = random.choice(non_pad)
                labels[i] = seq[i]
                seq[i] = self.mask_token
        return {
            "seq": torch.tensor(seq, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
