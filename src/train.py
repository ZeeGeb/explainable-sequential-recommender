# file: src/train.py
"""
Trains a recommendation backbone (SASRec, BERT4Rec, or the Popularity
sanity-check baseline) on a processed, core-filtered interaction CSV, using
the leave-one-out temporal split described in the methodology.

Runs training across all configured random seeds, reports mean/std ranking
metrics, and persists:
  - a model checkpoint for the first seed (used downstream by
    generate_explanations.py, since attribution needs one concrete model)
  - the item<->index vocabulary (needed to map ids back to items for evidence
    retrieval and prompts)
  - a metrics summary json for the notebook to load

Usage:
    python -m src.train --config configs/beauty.yaml
    python -m src.train --config configs/beauty.yaml --backbone bert4rec
    python -m src.train --config configs/beauty.yaml --backbone popularity
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.sequence import (
    load_sequences, build_vocab, build_user_sequences, temporal_split,
    MaskedSeqDataset, SASRecPaperDataset,
)
from src.models.sasrec import SASRec, BERT4Rec, PopularityRecommender
from src.eval.ranking import evaluate_next_item, evaluate_sasrec_sampled
from src.eval.stats import summarize_across_seeds


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_sasrec(train_seq, num_items: int, cfg: Dict, device: str) -> SASRec:
    """
    Faithful port of the SASRec.pytorch reference's training loop (main.py):
    whole-sequence teacher-forcing via SASRecPaperDataset, BCEWithLogitsLoss
    computed only at non-padding target positions, Adam with betas=(0.9, 0.98)
    matching the reference exactly. `training.num_neg` in the config is not
    consumed here -- the reference always samples exactly one negative per
    position; that knob only applies to other backbones' training.
    """
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    dataset = SASRecPaperDataset(train_seq, num_items=num_items, seq_len=model_cfg["seq_len"])
    loader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=True)

    model = SASRec(
        num_items=num_items,
        seq_len=model_cfg["seq_len"],
        emb_dim=model_cfg["emb_dim"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)
    bce_criterion = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"], betas=(0.9, 0.98))

    for epoch in range(train_cfg["epochs"]):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            seq = batch["seq"].to(device)
            pos = batch["pos"].to(device)
            neg = batch["neg"].to(device)

            pos_logits, neg_logits = model(seq, pos, neg)
            pos_labels = torch.ones_like(pos_logits)
            neg_labels = torch.zeros_like(neg_logits)

            valid = pos.ne(0)  # only score positions that have a real target, matching the reference
            loss = bce_criterion(pos_logits[valid], pos_labels[valid])
            loss += bce_criterion(neg_logits[valid], neg_labels[valid])

            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            n_batches += 1
        print(f"[sasrec] epoch={epoch + 1}/{train_cfg['epochs']} loss={total_loss / max(n_batches, 1):.4f}")

    return model


def train_bert4rec(train_seq, num_items: int, cfg: Dict, device: str) -> BERT4Rec:
    model_cfg, train_cfg = cfg["model"], cfg["training"]
    dataset = MaskedSeqDataset(
        train_seq, num_items=num_items, seq_len=model_cfg["seq_len"], mask_prob=train_cfg.get("mask_prob", 0.2)
    )
    loader = DataLoader(dataset, batch_size=train_cfg["batch_size"], shuffle=True)

    model = BERT4Rec(
        num_items=num_items,
        seq_len=model_cfg["seq_len"],
        emb_dim=model_cfg["emb_dim"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg.get("weight_decay", 0.0))
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(train_cfg["epochs"]):
        model.train()
        total_loss = 0.0
        for batch in loader:
            seq = batch["seq"].to(device)
            labels = batch["labels"].to(device)
            hidden = model(seq)  # [B, L, D] — cheap, no vocabulary projection yet

            # Project to vocabulary logits only at the masked positions, not
            # every position in every sequence: with a catalog of a few
            # hundred thousand items, projecting all B*L positions every
            # batch (instead of just the ~mask_prob fraction that's actually
            # labeled) is what exhausts memory on a modest instance.
            mask_positions = labels.ne(0)  # [B, L]
            selected_hidden = hidden[mask_positions]  # [num_masked, D]
            selected_labels = labels[mask_positions]  # [num_masked]
            logits = model.project(selected_hidden)  # [num_masked, V]

            loss = loss_fn(logits, selected_labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        print(f"[bert4rec] epoch={epoch + 1}/{train_cfg['epochs']} loss={total_loss / max(len(loader), 1):.4f}")

    return model


def run_seed(backbone: str, train_seq, test_target, num_items: int, cfg: Dict, seed: int, device: str):
    set_seed(seed)
    seq_len = cfg["model"]["seq_len"]
    k = cfg["eval"]["ranking_k"]

    if backbone == "sasrec":
        model = train_sasrec(train_seq, num_items, cfg, device)
        # Sampled-negative protocol (100 random negatives + the true item),
        # matching the original SASRec paper's reported metric -- not the
        # full-catalog ranking the other backbones below use. See
        # src/eval/ranking.py's module docstring for why these differ.
        metrics = evaluate_sasrec_sampled(model, train_seq, test_target, seq_len, device=device, k=k, seed=seed)
        return model, metrics
    elif backbone == "bert4rec":
        model = train_bert4rec(train_seq, num_items, cfg, device)
    elif backbone == "popularity":
        model = PopularityRecommender(num_items).fit(train_seq)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    metrics = evaluate_next_item(model, train_seq, test_target, seq_len, k=k, device=device)
    return model, metrics


def train_backbone(cfg: Dict, backbone: str, device: str) -> Dict:
    """
    Trains `backbone` across every seed in cfg["training"]["seeds"], evaluates
    ranking metrics for each seed, and persists a checkpoint (first seed) plus
    a ranking summary json. Returns {"per_seed": [...], "summary": {...}}.
    Reused by both the train.py CLI and run_experiments.py's orchestration.
    """
    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    num_items = len(item2idx)
    user_seqs = build_user_sequences(df, item2idx, cfg["model"]["seq_len"])
    train_seq, valid_target, test_target = temporal_split(user_seqs)

    print(f"Users: {len(user_seqs)} | Items: {num_items} | Backbone: {backbone} | Device: {device}")

    seeds = cfg["training"]["seeds"]
    seed_metrics = []
    first_model = None
    for seed in seeds:
        model, metrics = run_seed(backbone, train_seq, test_target, num_items, cfg, seed, device)
        print(f"seed={seed} metrics={metrics}")
        seed_metrics.append(metrics)
        if first_model is None:
            first_model = model

    summary = summarize_across_seeds(seed_metrics)

    results_dir = Path(cfg["paths"]["results_dir"])
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / f"ranking_{backbone}.json", "w") as f:
        json.dump({"per_seed": seed_metrics, "summary": summary}, f, indent=2)

    with open(checkpoint_dir / "item2idx.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in item2idx.items()}, f)

    if backbone != "popularity":
        torch.save(first_model.state_dict(), checkpoint_dir / f"{backbone}.pt")
        with open(checkpoint_dir / f"{backbone}_config.json", "w") as f:
            json.dump({"num_items": num_items, **cfg["model"]}, f, indent=2)

    print(f"\nSaved ranking summary to {results_dir / f'ranking_{backbone}.json'}")
    print(json.dumps(summary, indent=2))
    return {"per_seed": seed_metrics, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbone", default=None, help="Override model.backbone from the config")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    backbone = args.backbone or cfg["model"]["backbone"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_backbone(cfg, backbone, device)


if __name__ == "__main__":
    main()
