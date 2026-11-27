# file: src/models/sasrec.py
"""
Recommendation backbones used in the experiment suite.

SASRec is a faithful port of the reference PyTorch implementation at
https://github.com/pmixer/SASRec.pytorch -- the PyTorch port the original
paper authors' own repository (kang205/SASRec) links to as "the" PyTorch
implementation (Apache-2.0). Ported deliberately, rather than reimplemented,
because the thesis scope statement is explicit that SASRec is used as a
publicly available backbone and is not itself a novel contribution.

Faithfully ported from the reference:
  - No key_padding_mask. Padding is handled purely via padding_idx=0 on both
    item_emb and pos_emb, so padding positions contribute zero vectors to
    attention rather than being hard-excluded. (This is also what avoids a
    NaN-propagation bug this project's earlier from-scratch implementation
    had: combining a hard key_padding_mask with causal masking gives every
    padding position zero valid keys under causal masking, producing 0/0 in
    softmax; the mask's additive -inf bias cannot suppress an already-NaN
    raw score in the next layer, so the NaN leaks into every later position,
    including the final one every prediction is read from.)
  - Item embeddings scaled by sqrt(emb_dim); position ids run 1..seq_len and
    are zeroed at padding steps (matching pos_emb's own padding_idx=0).
  - Post-norm transformer block ordering (attention -> residual -> LayerNorm
    -> feed-forward -> residual -> LayerNorm), matching the reference's
    default (non-"norm_first") configuration.
  - Conv1d-based (kernel_size=1) position-wise feed-forward network.
  - Xavier-normal initialisation applied to every parameter, with the
    padding rows of item_emb/pos_emb explicitly re-zeroed afterward.
  - forward(seq, pos, neg) trains on the whole (right-aligned, padded)
    sequence at once -- next-item prediction at every valid position in a
    single pass, not one truncated prefix per training example.
  - predict(seq, item_indices) scores an explicit candidate set against the
    final position's representation, for the sampled-negative evaluation
    protocol the original paper reports (see src/eval/ranking.py).

Deliberately adapted from the reference (documented, not hidden):
  - Their raw `.txt`-file data loading (data_partition/build_index) is
    replaced by this project's processed-CSV pipeline (src/data/sequence.py),
    since the explanation stage needs review/metadata columns their format
    has no concept of.
  - Their multiprocessing WarpSampler (background worker processes feeding a
    Queue) is replaced by a standard torch DataLoader over
    SASRecPaperDataset (src/data/sequence.py) -- same per-user sampling
    logic, without multiprocessing fragility on a memory-constrained
    instance.
  - nn.MultiheadAttention(batch_first=True) is used directly instead of
    their manual pre/post transpose(0, 1) calls around a seq-first
    attention call. Mathematically identical; a newer-PyTorch-API choice.
  - score_items()/full_sort_scores() are added as thin compatibility shims
    (built on the same log2feats/predict machinery) so this codebase's
    attribution and counterfactual-faithfulness modules, which need a score
    for one or a few explicit candidate items rather than a full ranking
    against a shared candidate list, can call SASRec the same way they call
    the other backbones.

BERT4Rec and PopularityRecommender below are unrelated to this port and are
unchanged: the thesis scope statement retains them as optional baselines
("where implemented"), not a requirement, and they do not share code with
the ported SASRec classes.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# SASRec: faithful port (see module docstring)
# ---------------------------------------------------------------------------

class SASRecPointWiseFeedForward(nn.Module):
    """Conv1d-based (kernel_size=1) position-wise FFN, matching the reference exactly."""

    def __init__(self, hidden_units: int, dropout_rate: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2)  # Conv1d expects (N, C, Length)
        return outputs


class SASRec(nn.Module):
    def __init__(self, num_items: int, seq_len: int, emb_dim: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.num_items = num_items
        self.seq_len = seq_len
        self.emb_dim = emb_dim

        self.item_emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(seq_len + 1, emb_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(p=dropout)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        self.last_layernorm = nn.LayerNorm(emb_dim, eps=1e-8)

        for _ in range(n_layers):
            self.attention_layernorms.append(nn.LayerNorm(emb_dim, eps=1e-8))
            self.attention_layers.append(nn.MultiheadAttention(emb_dim, n_heads, dropout=dropout, batch_first=True))
            self.forward_layernorms.append(nn.LayerNorm(emb_dim, eps=1e-8))
            self.forward_layers.append(SASRecPointWiseFeedForward(emb_dim, dropout))

        # Reference applies Xavier-normal init to every parameter, then
        # explicitly re-zeros the padding rows (redundant with padding_idx=0
        # but kept for exact fidelity to the reference's init procedure).
        for _, param in self.named_parameters():
            try:
                nn.init.xavier_normal_(param.data)
            except ValueError:
                pass  # 1-D parameters (biases, LayerNorm weights) can't take Xavier init; left at their default
        self.pos_emb.weight.data[0, :] = 0
        self.item_emb.weight.data[0, :] = 0

    def log2feats(self, seq_ids: torch.Tensor) -> torch.Tensor:
        bsz, slen = seq_ids.size()
        x = self.item_emb(seq_ids) * (self.emb_dim ** 0.5)

        positions = torch.arange(1, slen + 1, device=seq_ids.device).unsqueeze(0).expand(bsz, -1)
        positions = positions * seq_ids.ne(0).long()  # zero position id at padding steps -> pos_emb padding row
        x = x + self.pos_emb(positions)
        x = self.emb_dropout(x)

        attn_mask = ~torch.tril(torch.ones(slen, slen, dtype=torch.bool, device=seq_ids.device))

        for i in range(len(self.attention_layers)):
            attn_out, _ = self.attention_layers[i](x, x, x, attn_mask=attn_mask, need_weights=False)
            x = self.attention_layernorms[i](x + attn_out)
            x = self.forward_layernorms[i](x + self.forward_layers[i](x))

        return self.last_layernorm(x)

    def forward(self, seq_ids: torch.Tensor, pos_ids: torch.Tensor, neg_ids: torch.Tensor):
        """Training forward: returns (pos_logits, neg_logits), each [B, L] -- one pair per sequence position."""
        log_feats = self.log2feats(seq_ids)
        pos_embs = self.item_emb(pos_ids)
        neg_embs = self.item_emb(neg_ids)
        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)
        return pos_logits, neg_logits

    def predict(self, seq_ids: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        """Inference: scores `item_indices` ([B, K]) against the final position's representation -> [B, K]."""
        log_feats = self.log2feats(seq_ids)
        final_feat = log_feats[:, -1, :]  # [B, D]
        item_embs = self.item_emb(item_indices)  # [B, K, D]
        return (item_embs * final_feat.unsqueeze(1)).sum(dim=-1)

    # -- compatibility shims for this codebase's attribution/faithfulness modules --
    def score_items(self, seq_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """
        item_ids: [B] (one item per sequence) or [B, K] (K items per sequence).
        Not part of the reference API -- added so attribution.py and
        faithfulness.py, which need a score for one or a few explicit
        candidate items, can call SASRec the same way as the other backbones.
        Same underlying dot product as predict()/forward()'s pos_logits.
        """
        log_feats = self.log2feats(seq_ids)
        final_feat = log_feats[:, -1, :]  # [B, D]
        item_vecs = self.item_emb(item_ids)  # [B, D] or [B, K, D]
        if item_vecs.dim() == 3:
            return (final_feat.unsqueeze(1) * item_vecs).sum(dim=-1)  # [B, K]
        return (final_feat * item_vecs).sum(dim=-1)  # [B]

    def full_sort_scores(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """
        Scores every item in the catalog. Not used by the primary (sampled-
        negative) evaluation protocol in src/eval/ranking.py -- kept only for
        optional supplementary full-ranking analysis.
        """
        log_feats = self.log2feats(seq_ids)
        final_feat = log_feats[:, -1, :]
        item_mat = self.item_emb.weight[1:]  # exclude padding row
        return final_feat @ item_mat.T


class ExplainedSASRec(nn.Module):
    """
    Embedding-input wrapper around SASRec for Captum attribution: replays
    log2feats starting from a given input embedding tensor (already
    item+position combined and scaled) rather than recomputing it from
    integer ids, so Captum's IntegratedGradients can interpolate between a
    baseline and the actual input embedding.
    """

    def __init__(self, model: SASRec):
        super().__init__()
        self.model = model

    def forward(self, input_embeds: torch.Tensor, target_item_ids: torch.Tensor) -> torch.Tensor:
        x = input_embeds
        slen = x.size(1)
        attn_mask = ~torch.tril(torch.ones(slen, slen, dtype=torch.bool, device=x.device))

        for i in range(len(self.model.attention_layers)):
            attn_out, _ = self.model.attention_layers[i](x, x, x, attn_mask=attn_mask, need_weights=False)
            x = self.model.attention_layernorms[i](x + attn_out)
            x = self.model.forward_layernorms[i](x + self.model.forward_layers[i](x))
        x = self.model.last_layernorm(x)

        final_feat = x[:, -1, :]
        item_vec = self.model.item_emb(target_item_ids)
        return (final_feat * item_vec).sum(dim=-1)


# ---------------------------------------------------------------------------
# BERT4Rec / PopularityRecommender: unchanged, optional ("where implemented")
# baselines per the thesis scope statement. Independent of the SASRec port
# above -- share no code with it.
# ---------------------------------------------------------------------------

class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Self-attention block used by BERT4Rec (bidirectional, no causal mask)."""

    def __init__(self, hidden_size: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ffn = PointWiseFeedForward(hidden_size, dropout)
        self.ln2 = nn.LayerNorm(hidden_size)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        attn_out, _ = self.attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.ln1(x + attn_out)
        x = self.ln2(x + self.ffn(x))

        if key_padding_mask is not None:
            # Without a causal mask, a padding query position always has at
            # least one valid (non-padding) key available under bidirectional
            # attention, so this never hits the all-keys-masked NaN case
            # SASRec's causal masking could. Zeroing padding rows after every
            # block is kept anyway as a harmless safety net.
            x = x.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return x


class BERT4Rec(nn.Module):
    """
    Bidirectional cloze-trained baseline. Uses the same TransformerBlock as
    SASRec but without a causal mask, and is trained to recover randomly
    masked items rather than predict the next one.
    """

    def __init__(self, num_items: int, seq_len: int, emb_dim: int, n_heads: int, n_layers: int, dropout: float):
        super().__init__()
        self.num_items = num_items
        self.seq_len = seq_len
        self.mask_token = num_items + 1
        # +2: index 0 padding, index num_items+1 mask token
        self.item_emb = nn.Embedding(num_items + 2, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(seq_len, emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([TransformerBlock(emb_dim, n_heads, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(emb_dim)
        self.output_bias = nn.Parameter(torch.zeros(num_items + 2))

    def encode_seq(self, seq_ids: torch.Tensor) -> torch.Tensor:
        bsz, slen = seq_ids.size()
        pos = torch.arange(slen, device=seq_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.item_emb(seq_ids) + self.pos_emb(pos)
        x = self.dropout(x)

        key_padding_mask = seq_ids.eq(0)
        for block in self.blocks:
            x = block(x, attn_mask=None, key_padding_mask=key_padding_mask)
        return self.ln(x)

    def forward(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """Returns contextualized hidden states [B, L, D] — no vocabulary projection yet."""
        return self.encode_seq(seq_ids)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        """
        Projects hidden states to item-vocabulary logits: hidden [*, D] -> [*, V].
        Kept as a separate step from forward() so callers only ever pay the
        O(vocab_size) cost for the positions they actually need a prediction
        at, instead of for every position in every sequence in every batch —
        materializing [B, L, num_items] logits for a catalog of a few hundred
        thousand items is what actually exhausts memory on a modest instance.
        """
        return hidden @ self.item_emb.weight.T + self.output_bias

    def full_sort_scores(self, seq_ids: torch.Tensor) -> torch.Tensor:
        """
        Scores every item as the next interaction given a raw (unmasked) history.
        Following the standard BERT4Rec inference protocol, a mask token is
        appended to the end of the sequence (dropping the oldest position to
        keep a fixed length) and the output distribution at that masked
        position is used as the prediction, since the model was never trained
        to read out a next-item prediction from an ordinary (non-mask) token.
        Only that one position is ever projected to vocabulary logits.
        """
        bsz = seq_ids.size(0)
        mask_col = torch.full((bsz, 1), self.mask_token, dtype=seq_ids.dtype, device=seq_ids.device)
        masked_seq = torch.cat([seq_ids[:, 1:], mask_col], dim=1)
        hidden = self.forward(masked_seq)
        last_logits = self.project(hidden[:, -1, :])
        return last_logits[:, 1:self.num_items + 1]  # drop padding col and mask-token col


class PopularityRecommender:
    """Non-parametric baseline: ranks all items by training-set interaction frequency."""

    def __init__(self, num_items: int):
        self.num_items = num_items
        self.scores = torch.zeros(num_items)

    def fit(self, train_seq: Dict[str, List[int]]) -> "PopularityRecommender":
        counts = Counter()
        for seq in train_seq.values():
            counts.update(item_idx for item_idx in seq if item_idx != 0)
        for item_idx, c in counts.items():
            self.scores[item_idx - 1] = c
        return self

    def full_sort_scores(self, seq_ids: torch.Tensor) -> torch.Tensor:
        bsz = seq_ids.size(0)
        return self.scores.unsqueeze(0).expand(bsz, -1).clone()
