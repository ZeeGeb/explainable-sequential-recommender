# file: src/eval/robustness_check.py
"""
Explanation robustness check (thesis Sec 3.8.5): "repeated generation and/or
controlled prompt perturbation... determine whether the central justification
remains semantically stable when inconsequential aspects of the generation
setting are changed."

Plain repeated generation is not informative here: decoding is deterministic
(temperature=0 / do_sample=False in both src/explain/generator.py and
src/explain/openai_generator.py, deliberately, for cross-generator
comparability) -- calling generate() twice on an unchanged prompt would
trivially return the identical string and test nothing. This instead
perturbs one INCONSEQUENTIAL aspect of the prompt: the order evidence
passages (or raw history items) are listed in, which carries no semantic
meaning about why an item was recommended. A robust explanation pipeline
should produce a semantically near-identical explanation regardless of that
ordering; a fragile one will not. Stability is measured as BERTScore F1
between the original-order and shuffled-order explanations.

Does not reuse any saved generation results -- regenerates two explanations
(original-order, shuffled-order) per sampled user, so budget accordingly
(2x generation calls for n_users, much cheaper than a full n=100 run since
this is meant to run on a smaller subsample).

Usage:
    python -m src.eval.robustness_check --config configs/beauty_dev_flant5base.yaml \\
        --variant attribution_retrieval --n_users 20
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Dict

import yaml

from src.generate_explanations import load_model, get_generator, get_retriever, item_text_lookup
from src.data.sequence import load_sequences, build_vocab, build_user_sequences, temporal_split, pad_sequence
from src.explain.attribution import integrated_gradients_attribution
from src.explain.prompts import build_prompt
from src.eval.text_metrics import compute_bertscore


def run(cfg: Dict, variant: str, n_users: int, seed: int = 7) -> Dict:
    device = "cpu"
    exp_cfg = cfg["explanation"]
    seq_len = cfg["model"]["seq_len"]
    topm = exp_cfg["top_m_influential"]
    topk = exp_cfg["retrieval_topk"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    idx2item = {v: k for k, v in item2idx.items()}
    item_texts = item_text_lookup(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], device)
    retriever = get_retriever(cfg, df)
    generator = get_generator(exp_cfg, device)

    rng = random.Random(seed)
    eligible_users = [uid for uid in test_target if len(train_seq.get(uid, [])) > 0]
    sample_users = rng.sample(eligible_users, min(n_users, len(eligible_users)))

    originals, perturbed = [], []
    for uid in sample_users:
        hist = train_seq[uid][-seq_len:]
        seq_ids = pad_sequence(hist, seq_len)
        target_idx = test_target[uid]
        target_item_id = idx2item[target_idx]
        target_text = item_texts.get(target_item_id, str(target_item_id))

        top_positions, _ = integrated_gradients_attribution(
            model, seq_ids, target_idx, device, ig_steps=exp_cfg["ig_steps"], topm=topm
        )
        influential_indices = [seq_ids[p] for p in top_positions if seq_ids[p] != 0]
        influential_item_ids = [idx2item[i] for i in influential_indices]
        influential_texts = [item_texts.get(i, "") for i in influential_item_ids]
        history_query = " ".join(influential_texts)
        raw_history_ids = [idx2item[i] for i in hist if i != 0][-10:]

        if variant == "raw_history":
            raw_history_texts = [item_texts.get(i, "") for i in raw_history_ids]
            prompt = build_prompt(
                "raw_history", user_id=uid, target_item_id=target_item_id,
                target_item_text=target_text, raw_history_texts=raw_history_texts,
            )
            shuffled = list(raw_history_texts)
            rng.shuffle(shuffled)
            prompt_perturbed = build_prompt(
                "raw_history", user_id=uid, target_item_id=target_item_id,
                target_item_text=target_text, raw_history_texts=shuffled,
            )
        else:
            guided = variant == "attribution_retrieval"
            evidence_docs = retriever.retrieve(
                target_query=target_text, history_query=(history_query if guided else None),
                topk=topk, exclude={(str(uid), str(target_item_id))},
            )
            hist_ids = influential_item_ids if guided else raw_history_ids
            prompt = build_prompt(
                variant, user_id=uid, target_item_id=target_item_id,
                history_item_ids=hist_ids, evidence_docs=evidence_docs,
            )
            shuffled_docs = list(evidence_docs)
            rng.shuffle(shuffled_docs)
            prompt_perturbed = build_prompt(
                variant, user_id=uid, target_item_id=target_item_id,
                history_item_ids=hist_ids, evidence_docs=shuffled_docs,
            )

        originals.append(generator.generate(prompt))
        perturbed.append(generator.generate(prompt_perturbed))

    stability = compute_bertscore(perturbed, originals)
    return {
        "variant": variant,
        "n_users": len(sample_users),
        "stability_bertscore": stability,
        "example_pairs": [
            {"original": o, "shuffled_evidence_order": p}
            for o, p in zip(originals[:3], perturbed[:3])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", required=True, choices=["raw_history", "retrieval_only", "attribution_retrieval"])
    parser.add_argument("--n_users", type=int, default=20)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    result = run(cfg, args.variant, args.n_users)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
