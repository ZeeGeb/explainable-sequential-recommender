# file: src/generate_explanations.py
"""
Runs the explanation stage (attribution -> retrieval -> prompt -> generation)
over a sample of test users, for each ablation variant:

- raw_history:           no retrieval, no attribution guidance
- retrieval_only:        retrieval guided by the target item alone
- attribution_retrieval: the full proposed method (Integrated-Gradients
                            attribution guides evidence retrieval)

For every sample, also computes three separate evaluation dimensions, since
a single "groundedness" number conflates two very different things: an
explanation that mostly copies its evidence verbatim trivially scores as
"grounded" without being a real explanation. Each dimension has a documented
lineage -- published standard, published method adapted to this task, or
justified custom diagnostic (see the module docstrings in src/eval/ for
which is which):
- Groundedness: is the explanation supported by the evidence? A lexical
    claim-support PROXY, not a published metric (src/eval/groundedness.py).
- Faithfulness: does it reflect what actually influenced SASRec? Two
    components, following ERASER's alignment-vs-behaviour distinction
    (DeYoung et al. 2020): attribution alignment (citation_precision) and
    the counterfactual removal test (relative_score_drop_influential vs
    _random/_low_attribution controls), src/eval/faithfulness.py.
- Synthesis: did the generator transform the evidence, or just reproduce
    it? Two measures kept deliberately separate: extractiveness_score (the
    quality gate's own optimization target) and extractive_coverage_density
    (Grusky et al. 2018, the independent literature-anchored evaluation
    metric) -- see src/eval/extractiveness.py for why conflating them would
    make "the gate improved synthesis" true by construction.
- BLEU / ROUGE-L / BERTScore against the user's own review of the target
    item, used as a reference explanation (the standard "review-as-
    explanation" convention from PETER/ERRA-style evaluation).

A post-generation quality gate (src/explain/quality_gate.py) checks each
explanation against the two dominant failure modes found in that review
(high extractiveness, prompt/evidence-structure leakage) and allows exactly
ONE deterministically-perturbed retry if it fails -- not resampling, which
would optimize generation directly against the evaluation metric. Both the
first-pass outcome and the retry outcome are recorded and reported
(first_pass_failure_rate, retry_success_rate), not hidden behind only the
final cleaned output.

Requires a trained SASRec checkpoint (see src/train.py) and, optionally, a
prebuilt evidence index (see src/data/build_evidence.py) — if no prebuilt
index is found, the evidence store is built in-memory from the processed CSV.

Usage:
    python -m src.generate_explanations --config configs/beauty.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml

from src.data.sequence import load_sequences, build_vocab, build_user_sequences, temporal_split, pad_sequence
from src.data.build_evidence import build_evidence_passages
from src.models.sasrec import SASRec
from src.explain.attribution import integrated_gradients_full, top_m_from_magnitude, classify_signed_direction
from src.explain.retrieval import EvidenceRetriever
from src.explain.prompts import build_prompt
from src.explain.generator import FLANGenerator
from src.explain.openai_generator import OpenAIGenerator
from src.explain.gpt2_generator import GPT2Generator
from src.explain.quality_gate import gate_check, worst_passage_index, RETRY_INSTRUCTION
from src.eval.groundedness import clause_groundedness
from src.eval.faithfulness import counterfactual_score_drop, attribution_citation_overlap, corpus_faithfulness
from src.eval.text_metrics import compute_text_metrics
from src.eval.extractiveness import extractiveness_score, extractive_coverage_density
from src.eval.personalization import personalization_support


def load_model(checkpoint_dir: str, device: str) -> SASRec:
    checkpoint_dir = Path(checkpoint_dir)
    with open(checkpoint_dir / "sasrec_config.json") as f:
        model_cfg = json.load(f)
    model = SASRec(
        num_items=model_cfg["num_items"],
        seq_len=model_cfg["seq_len"],
        emb_dim=model_cfg["emb_dim"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        dropout=model_cfg["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_dir / "sasrec.pt", map_location=device))
    model.eval()
    return model


def item_text_lookup(df) -> Dict[str, str]:
    """One representative 'title: ... metadata: ...' text per item, used for retrieval queries and prompts."""
    lookup = {}
    for item_id, group in df.groupby("item_id"):
        row = group.iloc[0]
        lookup[item_id] = f"{row.get('item_title', '')}. {row.get('item_meta', '')}".strip()
    return lookup


def get_generator(exp_cfg: Dict, device: str):
    """`generator_backend` defaults to "flan" for backward compatibility with every
    existing config. Set it to "openai" + `generator_model` (e.g. gpt-4o-mini) to
    swap in OpenAIGenerator instead -- same prompts, same quality gate, same
    metrics, so results are directly comparable to the FLAN-T5 runs. Set it to
    "gpt2" + `generator_model` (e.g. gpt2) for GPT2Generator -- a deliberately
    weaker, non-instruction-tuned data point at the opposite end of the
    generator-capacity spectrum from GPT-4o-mini (see src/explain/gpt2_generator.py)."""
    backend = exp_cfg.get("generator_backend", "flan")
    if backend == "openai":
        return OpenAIGenerator(exp_cfg["generator_model"])
    if backend == "gpt2":
        return GPT2Generator(exp_cfg["generator_model"], device)
    return FLANGenerator(exp_cfg["flan_model"], device)


def get_retriever(cfg: Dict, df) -> EvidenceRetriever:
    exp_cfg = cfg["explanation"]
    retriever = EvidenceRetriever(exp_cfg["retriever_model"], weights=exp_cfg["retrieval_weights"])
    index_dir = Path(cfg["dataset"]["evidence_dir"])
    if (index_dir / "index.faiss").exists():
        print(f"Loading prebuilt evidence index from {index_dir}")
        retriever.load(str(index_dir))
    else:
        print("No prebuilt evidence index found, building one in-memory from the processed CSV.")
        passages = build_evidence_passages(df)
        retriever.build(passages)
    return retriever


def run(cfg: Dict) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp_cfg = cfg["explanation"]
    seq_len = cfg["model"]["seq_len"]
    topm = exp_cfg["top_m_influential"]
    topk = exp_cfg["retrieval_topk"]
    qg_enabled = exp_cfg.get("quality_gate_enabled", True)
    qg_threshold = exp_cfg.get("quality_gate_extractiveness_threshold", 0.5)
    qg_retry_repetition_penalty = exp_cfg.get("quality_gate_retry_repetition_penalty", 1.8)

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    idx2item = {v: k for k, v in item2idx.items()}
    item_texts = item_text_lookup(df)

    # user_id, item_id -> the review that user wrote for that item (reference explanation)
    review_lookup = {
        (row["user_id"], row["item_id"]): str(row.get("review_text", "") or "")
        for _, row in df.iterrows()
    }

    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], device)
    retriever = get_retriever(cfg, df)
    generator = get_generator(exp_cfg, device)

    rng = random.Random(42)
    control_rng = random.Random(123)  # separate stream for counterfactual controls, so it never
                                        # entangles with the user-sampling draw sequence above
    eligible_users = [uid for uid in test_target if len(train_seq.get(uid, [])) > 0]
    sample_users = rng.sample(eligible_users, min(exp_cfg["num_eval_users"], len(eligible_users)))

    variants = [v for v in exp_cfg["variants"] if v != "none"]
    variant_records: Dict[str, List[Dict]] = {v: [] for v in variants}
    faithfulness_records: List[Dict] = []
    # computational efficiency (thesis Sec 3.8.6): per-call wall-clock time for
    # each pipeline stage, reported as mean/total in the final summary
    timing: Dict[str, List[float]] = {"attribution": [], "retrieval": [], "generation": []}

    for uid in sample_users:
        hist = train_seq[uid][-seq_len:]
        seq_ids = pad_sequence(hist, seq_len)
        target_idx = test_target[uid]
        target_item_id = idx2item[target_idx]
        target_text = item_texts.get(target_item_id, str(target_item_id))
        reference = review_lookup.get((uid, target_item_id), "")

        # ONE Captum call per user for every condition this script can
        # generate -- B/C's magnitude-based top-m selections and D/
        # "B+direction"'s signed lookups all derive from this single
        # (magnitude, signed) pair, never a second IG call for the same
        # (user, target) under the hood. Previously each new condition added
        # its own extra integrated_gradients_attribution()/_full() call;
        # mathematically harmless (IG/Captum is deterministic, no
        # randomness), but wasteful and a needless reproducibility surface.
        _t0 = time.perf_counter()
        magnitude_full, signed_full = integrated_gradients_full(
            model, seq_ids, target_idx, device, ig_steps=exp_cfg["ig_steps"]
        )
        timing["attribution"].append(time.perf_counter() - _t0)
        non_pad_signed_full = [signed_full[i] for i in range(len(seq_ids)) if seq_ids[i] != 0]

        top_positions, ig_scores = top_m_from_magnitude(magnitude_full, seq_ids, topm)
        influential_indices = [seq_ids[p] for p in top_positions if seq_ids[p] != 0]
        influential_item_ids = [idx2item[i] for i in influential_indices]
        influential_texts = [item_texts.get(i, "") for i in influential_item_ids]

        non_influential_indices = [i for i in hist if i not in influential_indices]
        other_item_ids = [idx2item[i] for i in non_influential_indices]
        other_texts = [item_texts.get(i, "") for i in other_item_ids]

        # Controls for the counterfactual faithfulness test (thesis Sec 3.8.4 /
        # ERASER comprehensiveness): the claim "IG-identified positions matter"
        # only holds if removing them drops the score MORE than removing an
        # arbitrary or deliberately-unimportant position set would.
        non_pad_positions = [i for i in range(len(seq_ids)) if seq_ids[i] != 0]
        remaining_positions = [i for i in non_pad_positions if i not in set(top_positions)]
        low_attribution_positions = sorted(remaining_positions, key=lambda i: ig_scores[i])[:len(top_positions)]
        random_positions = (
            control_rng.sample(remaining_positions, min(len(top_positions), len(remaining_positions)))
            if remaining_positions else []
        )

        cf = counterfactual_score_drop(
            model, seq_ids, target_idx, device,
            influential_positions=top_positions,
            random_positions=random_positions,
            low_attribution_positions=low_attribution_positions,
        )
        faithfulness_records.append({"user_id": uid, **cf})

        raw_history_ids = [idx2item[i] for i in hist if i != 0][-10:]
        raw_history_texts = [item_texts.get(i, "") for i in raw_history_ids]

        # Matched evidence-count controls (recent_3 / recent_10): isolate
        # SELECTION METHOD (recency vs. IG magnitude) from evidence count by
        # fixing count and swapping only the selection rule. raw_history_ids/
        # _texts above are already "last 10 non-pad items in order", so the
        # last 3 of that list are exactly the 3 most-recent items -- no
        # separate derivation needed. Retrieval below is still guided by
        # this selection's own text (history_query built from recent_N_texts,
        # not None), matching attribution_retrieval_v2/_top10's retrieval
        # MECHANISM -- the only deliberate difference from those conditions
        # is which items got selected, not how retrieval uses them. The
        # PROMPT template used for these (see the variant dispatch below)
        # is retrieval_only_v2's guided=False wording, not
        # attribution_retrieval_v2's guided=True wording -- the latter
        # tells the generator these items were "identified as influential
        # to the recommender's prediction", which would be a false claim
        # for recency-selected items and would reintroduce a confound into
        # the exact comparison this condition exists to remove.
        recent_3_ids = raw_history_ids[-3:]
        recent_3_texts = raw_history_texts[-3:]
        recent_3_query = " ".join(recent_3_texts)
        recent_10_ids = raw_history_ids
        recent_10_texts = raw_history_texts
        recent_10_query = " ".join(recent_10_texts)

        history_query = " ".join(influential_texts)

        # Condition C (attribution_retrieval_v2_top10): the SAME magnitude-based
        # selection as attribution_retrieval_v2 above, just topm=10 instead of 3,
        # so the generator sees as many historical items as retrieval_only_v2's
        # fixed last-10 (evidence-COUNT parity -- isolates item count from the
        # prompt/retrieval mechanics, which are otherwise untouched). Computed
        # only when this variant is actually requested, so runs that don't ask
        # for it pay no extra IG cost. Deliberately reuses
        # integrated_gradients_attribution() unchanged -- no new selection logic,
        # same function B already calls, just a different topm.
        topm_top10 = exp_cfg.get("top_m_influential_top10")
        influential_item_ids_10: List[str] = []
        influential_texts_10: List[str] = []
        other_texts_10: List[str] = []
        history_query_10 = ""
        top_positions_10: List[int] = []
        # Condition D depends on C's selection (same items, per the explicit
        # requirement that D must not change WHICH items are picked) -- this
        # block runs whenever EITHER is requested, not just C alone, so a
        # config listing only the directional variant still computes it.
        needs_top10_selection = (
            "attribution_retrieval_v2_top10" in variants
            or "attribution_retrieval_v2_top10_directional" in variants
        )
        if needs_top10_selection:
            if topm_top10 is None:
                raise SystemExit("attribution_retrieval_v2_top10(_directional) requested but "
                                  "explanation.top_m_influential_top10 is not set in the config.")
            top_positions_10, _ = top_m_from_magnitude(magnitude_full, seq_ids, topm_top10)
            influential_indices_10 = [seq_ids[p] for p in top_positions_10 if seq_ids[p] != 0]
            influential_item_ids_10 = [idx2item[i] for i in influential_indices_10]
            influential_texts_10 = [item_texts.get(i, "") for i in influential_item_ids_10]
            history_query_10 = " ".join(influential_texts_10)
            # mirrors other_item_ids/other_texts above (full truncated history
            # minus the influential set), just for the topm=10 selection instead
            # of topm=3 -- NOT restricted to the last-10 raw_history_ids, since
            # the top-10 IG picks can come from anywhere in the full history.
            non_influential_indices_10 = [i for i in hist if i not in influential_indices_10]
            other_item_ids_10 = [idx2item[i] for i in non_influential_indices_10]
            other_texts_10 = [item_texts.get(i, "") for i in other_item_ids_10]

        # Condition D (attribution_retrieval_v2_top10_directional): the EXACT
        # SAME items as C (top_positions_10 above, untouched) -- only the
        # signed attribution value and derived SUPPORTS/OPPOSES/UNCLEAR label
        # per item are new. One extra IG call (integrated_gradients_full),
        # cheap relative to generation -- not worth restructuring the
        # magnitude-selection call above just to avoid a second cheap pass.
        signed_scores_10: List[float] = []
        direction_labels_10: List[str] = []
        influential_texts_directions_10: List[Tuple[str, str]] = []
        if "attribution_retrieval_v2_top10_directional" in variants:
            signed_scores_10 = [signed_full[p] for p in top_positions_10]
            direction_labels_10 = [classify_signed_direction(v, non_pad_signed_full) for v in signed_scores_10]
            influential_texts_directions_10 = list(zip(influential_texts_10, direction_labels_10))

        # Condition "B+direction" (attribution_retrieval_v2_directional): the
        # EXACT SAME 3 items as B (top_positions above, untouched) with
        # direction labels attached -- completes the 2x2 (evidence count x
        # direction-aware) design alongside B/C/D, isolating "does direction
        # alone help" at the ORIGINAL topm=3, independent of the evidence-
        # count change tested by C. Same mechanism as D's block above, just
        # against top_positions/influential_texts (topm=3) instead of the
        # _10 variants.
        signed_scores_3: List[float] = []
        direction_labels_3: List[str] = []
        influential_texts_directions_3: List[Tuple[str, str]] = []
        if "attribution_retrieval_v2_directional" in variants:
            signed_scores_3 = [signed_full[p] for p in top_positions]
            direction_labels_3 = [classify_signed_direction(v, non_pad_signed_full) for v in signed_scores_3]
            influential_texts_directions_3 = list(zip(influential_texts, direction_labels_3))

        # Per-variant "what counts as this variant's own historical/user evidence"
        # lookup, used below both for citation/personalization scoring and for
        # the evidence-count/size bookkeeping fields -- must vary per variant
        # since influential_texts (topm=3) is wrong for any other guidance set.
        guidance_texts_by_variant = {
            "retrieval_only_v2": raw_history_texts,
            "attribution_retrieval_v2": influential_texts,
            "attribution_retrieval_v2_directional": influential_texts,
            "attribution_retrieval_v2_top10": influential_texts_10,
            "attribution_retrieval_v2_top10_directional": influential_texts_10,
            "recent_3": recent_3_texts,
            "recent_10": recent_10_texts,
        }
        guidance_item_ids_by_variant = {
            "retrieval_only_v2": raw_history_ids,
            "attribution_retrieval_v2": influential_item_ids,
            "attribution_retrieval_v2_directional": influential_item_ids,
            "attribution_retrieval_v2_top10": influential_item_ids_10,
            "attribution_retrieval_v2_top10_directional": influential_item_ids_10,
            "recent_3": recent_3_ids,
            "recent_10": recent_10_ids,
        }
        other_texts_by_variant = {
            "attribution_retrieval_v2_directional": other_texts,
            "attribution_retrieval_v2_top10": other_texts_10,
            "attribution_retrieval_v2_top10_directional": other_texts_10,
        }

        for variant in variants:
            if variant == "raw_history":
                evidence_docs = []
                source_texts = list(raw_history_texts)
                prompt = build_prompt(
                    "raw_history",
                    user_id=uid, target_item_id=target_item_id,
                    target_item_text=target_text, raw_history_texts=source_texts,
                )
            elif variant == "retrieval_only":
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=None, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "retrieval_only",
                    user_id=uid, target_item_id=target_item_id,
                    history_item_ids=raw_history_ids, evidence_docs=evidence_docs,
                )
            elif variant == "attribution_retrieval":
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=history_query, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "attribution_retrieval",
                    user_id=uid, target_item_id=target_item_id,
                    history_item_ids=influential_item_ids, evidence_docs=evidence_docs,
                )
            elif variant == "attribution_retrieval_v2":
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=history_query, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                # groundedness/extractiveness are still scored against the retrieved
                # target evidence (same as v1, for direct comparability); the user
                # evidence (influential_texts) is checked separately via
                # personalization_support below, not folded into source_texts here
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "attribution_retrieval_v2",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_texts=influential_texts, evidence_docs=evidence_docs,
                )
            elif variant == "attribution_retrieval_v2_directional":
                # Same 3 items and same retrieval (history_query, unchanged)
                # as B -- only the prompt differs, attaching each item's
                # SUPPORTS/OPPOSES/UNCLEAR label. Completes the 2x2 design
                # alongside B/C/D: isolates direction-awareness at the
                # ORIGINAL evidence count, independent of C's count change.
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=history_query, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "attribution_retrieval_v2_top10_directional",  # reused template, count-agnostic
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_items=influential_texts_directions_3, evidence_docs=evidence_docs,
                )
            elif variant == "retrieval_only_v2":
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=None, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                # USER EVIDENCE is the user's raw history text here, not
                # IG-selected influential items -- this variant has no
                # attribution guidance by design, same as v1 retrieval_only
                prompt = build_prompt(
                    "retrieval_only_v2",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_texts=raw_history_texts, evidence_docs=evidence_docs,
                )
            elif variant == "attribution_retrieval_v2_top10":
                # Condition C: identical prompt builder/template to
                # attribution_retrieval_v2 (B) -- the whole point of this
                # condition is "same mechanism, more items", not a new prompt.
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=history_query_10, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "attribution_retrieval_v2",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_texts=influential_texts_10, evidence_docs=evidence_docs,
                )
            elif variant == "attribution_retrieval_v2_top10_directional":
                # Condition D: SAME items and SAME retrieval as C (reuses
                # history_query_10, the IG-selected-text query built from the
                # identical top_positions_10) -- only the prompt differs, by
                # attaching each item's SUPPORTS/OPPOSES/UNCLEAR label.
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=history_query_10, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "attribution_retrieval_v2_top10_directional",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_items=influential_texts_directions_10, evidence_docs=evidence_docs,
                )
            elif variant == "recent_3":
                # Matched control for attribution_retrieval_v2 (B/IG-3): same
                # retrieval mechanism (history-guided by this selection's own
                # text) and same evidence count, selection rule is recency
                # instead of IG magnitude. Uses retrieval_only_v2's prompt
                # template (guided=False) -- see the comment where
                # recent_3_texts is derived above for why.
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=recent_3_query, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "retrieval_only_v2",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_texts=recent_3_texts, evidence_docs=evidence_docs,
                )
            elif variant == "recent_10":
                # Matched control for attribution_retrieval_v2_top10 (C/IG-10),
                # same reasoning as recent_3 above, topm=10 instead of 3.
                _t0 = time.perf_counter()
                evidence_docs = retriever.retrieve(
                    target_query=target_text, history_query=recent_10_query, topk=topk,
                    exclude={(str(uid), str(target_item_id))},
                )
                timing["retrieval"].append(time.perf_counter() - _t0)
                source_texts = [d["text"] for d in evidence_docs]
                prompt = build_prompt(
                    "retrieval_only_v2",
                    user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                    user_evidence_texts=recent_10_texts, evidence_docs=evidence_docs,
                )
            else:
                continue

            evidence_texts_for_eval = source_texts
            _t0 = time.perf_counter()
            explanation = generator.generate(prompt)
            timing["generation"].append(time.perf_counter() - _t0)
            gate = gate_check(explanation, prompt, qg_threshold)

            retry_attempted = False
            retry_passed = None
            if qg_enabled and not gate["passed"]:
                retry_attempted = True
                retry_texts = list(source_texts)
                retry_docs = list(evidence_docs)
                if len(retry_texts) > 1:
                    worst_i = worst_passage_index(explanation, retry_texts)
                    del retry_texts[worst_i]
                    if retry_docs:
                        del retry_docs[worst_i]

                if variant == "raw_history":
                    prompt_retry = build_prompt(
                        "raw_history",
                        user_id=uid, target_item_id=target_item_id,
                        target_item_text=target_text, raw_history_texts=retry_texts,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "retrieval_only":
                    prompt_retry = build_prompt(
                        "retrieval_only",
                        user_id=uid, target_item_id=target_item_id,
                        history_item_ids=raw_history_ids, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "attribution_retrieval":
                    prompt_retry = build_prompt(
                        "attribution_retrieval",
                        user_id=uid, target_item_id=target_item_id,
                        history_item_ids=influential_item_ids, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "attribution_retrieval_v2":
                    prompt_retry = build_prompt(
                        "attribution_retrieval_v2",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_texts=influential_texts, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "attribution_retrieval_v2_directional":
                    prompt_retry = build_prompt(
                        "attribution_retrieval_v2_top10_directional",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_items=influential_texts_directions_3, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "attribution_retrieval_v2_top10":
                    prompt_retry = build_prompt(
                        "attribution_retrieval_v2",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_texts=influential_texts_10, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "attribution_retrieval_v2_top10_directional":
                    prompt_retry = build_prompt(
                        "attribution_retrieval_v2_top10_directional",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_items=influential_texts_directions_10, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "recent_3":
                    prompt_retry = build_prompt(
                        "retrieval_only_v2",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_texts=recent_3_texts, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                elif variant == "recent_10":
                    prompt_retry = build_prompt(
                        "retrieval_only_v2",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_texts=recent_10_texts, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )
                else:  # retrieval_only_v2
                    prompt_retry = build_prompt(
                        "retrieval_only_v2",
                        user_id=uid, target_item_id=target_item_id, target_item_text=target_text,
                        user_evidence_texts=raw_history_texts, evidence_docs=retry_docs,
                        extra_instruction=RETRY_INSTRUCTION,
                    )

                _t0 = time.perf_counter()
                explanation_retry = generator.generate(prompt_retry, repetition_penalty=qg_retry_repetition_penalty)
                timing["generation"].append(time.perf_counter() - _t0)
                gate_retry = gate_check(explanation_retry, prompt_retry, qg_threshold)
                retry_passed = gate_retry["passed"]

                # cap at one retry: use its result regardless of pass/fail, rather
                # than resampling until the metric happens to pass
                explanation = explanation_retry
                prompt = prompt_retry
                evidence_docs = retry_docs
                evidence_texts_for_eval = retry_texts

            grounding = clause_groundedness(explanation, evidence_texts_for_eval)
            # Per-variant guidance set, not a hardcoded topm=3 influential_texts --
            # that hardcoding was correct while attribution_retrieval_v2 was the
            # only IG-guided variant, but silently scores attribution_retrieval_v2_top10
            # against the wrong (3-item, not 10-item) evidence set otherwise.
            variant_guidance_texts = guidance_texts_by_variant.get(variant, influential_texts)
            variant_guidance_item_ids = guidance_item_ids_by_variant.get(variant, influential_item_ids)
            variant_other_texts = other_texts_by_variant.get(variant, other_texts)
            citation = attribution_citation_overlap(explanation, variant_guidance_texts, variant_other_texts)
            # measured against the full (possibly retry) prompt, not just
            # evidence_texts_for_eval, since a verbatim copy of the instructions/
            # history framing is just as much "not a synthesized explanation" as
            # a verbatim copy of the evidence itself
            extractiveness = extractiveness_score(explanation, prompt)
            synthesis_score = 1.0 - extractiveness
            # literature-anchored evaluation metric (Grusky et al. 2018), kept
            # independent of extractiveness_score above, which is the quality
            # gate's own optimization target -- see src/eval/extractiveness.py
            coverage_density = extractive_coverage_density(explanation, prompt)
            # scoped to the user's OWN evidence only, not the target-item evidence --
            # catches the specific failure mode of inferring a user preference from
            # reviews of the recommended item (see src/eval/personalization.py).
            personalization = personalization_support(explanation, variant_guidance_texts)

            # Evidence-count/size bookkeeping (requested explicitly, not derivable
            # after the fact from the saved prompt alone without re-parsing it):
            # word counts are a documented PROXY for token counts (no tokenizer
            # dependency wired into this project; see note below if exact OpenAI
            # token counts are needed later -- `pip install tiktoken`).
            n_valid_historical_items = sum(1 for t in variant_guidance_texts if t)
            historical_evidence_word_count = sum(len(t.split()) for t in variant_guidance_texts)
            prompt_word_count = len(prompt.split())

            variant_records[variant].append({
                "user_id": uid,
                "target_item_id": target_item_id,
                "influential_item_ids": variant_guidance_item_ids,
                "evidence_docs": evidence_docs,
                "prompt": prompt,
                "explanation": explanation,
                "reference": reference,
                # saved explicitly (not just reconstructable from prompt) so
                # groundedness can be recomputed at other thresholds post-hoc,
                # e.g. src/eval/groundedness_sensitivity.py, without regenerating
                "evidence_texts_for_eval": evidence_texts_for_eval,
                "groundedness": grounding["groundedness"],
                "unsupported_claim_rate": grounding["unsupported_claim_rate"],
                "extractiveness": extractiveness,
                "synthesis_score": synthesis_score,
                "coverage": coverage_density["coverage"],
                "density": coverage_density["density"],
                # evidence-count/size bookkeeping (word counts are a token-count
                # PROXY, not exact OpenAI tokenization -- see comment above)
                "n_valid_historical_items": n_valid_historical_items,
                "historical_evidence_word_count": historical_evidence_word_count,
                "prompt_word_count": prompt_word_count,
                # Condition D only -- empty for every other variant. Saved so a
                # later "does the explanation's stated direction for item X
                # agree with its signed IG attribution" audit doesn't need to
                # rerun the model to recover these.
                "historical_item_signed_scores": (
                    signed_scores_10 if variant == "attribution_retrieval_v2_top10_directional"
                    else signed_scores_3 if variant == "attribution_retrieval_v2_directional"
                    else []
                ),
                "historical_item_directions": (
                    direction_labels_10 if variant == "attribution_retrieval_v2_top10_directional"
                    else direction_labels_3 if variant == "attribution_retrieval_v2_directional"
                    else []
                ),
                "first_pass_failed": not gate["passed"],
                "first_pass_extractiveness": gate["extractiveness"],
                "first_pass_leak": gate["has_leak"],
                "retry_attempted": retry_attempted,
                "retry_passed": retry_passed,
                "has_personalization_claim": personalization["has_personalization_claim"],
                "unsupported_user_preference_rate": personalization["unsupported_user_preference_rate"],
                "n_personalization_clauses": personalization["n_personalization_clauses"],
                **citation,
            })

    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "faithfulness_counterfactual.json", "w") as f:
        json.dump(faithfulness_records, f, indent=2)

    # Thesis Sec 3.8.4 names counterfactual removal (Delta s = s(y|Su) - s(y|Su\ij))
    # as one of the two faithfulness components, alongside attribution-citation
    # overlap (reported per-variant below as mean_citation_precision). This was
    # being computed and written to faithfulness_counterfactual.json above but
    # never aggregated into the printed summary -- corpus_faithfulness() already
    # existed in src/eval/faithfulness.py for exactly this and was simply unused.
    faithfulness_aggregate = corpus_faithfulness(faithfulness_records)

    summary = {}
    for variant, records in variant_records.items():
        with open(results_dir / f"explanations_{variant}.json", "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)

        preds = [r["explanation"] for r in records]
        refs = [r["reference"] if r["reference"] else r["explanation"] for r in records]
        text_metrics = compute_text_metrics(preds, refs) if preds else {}

        n_retried = sum(1 for r in records if r["retry_attempted"])
        n_retry_passed = sum(1 for r in records if r["retry_attempted"] and r["retry_passed"])

        summary[variant] = {
            "n_samples": len(records),
            # -- dimension 1: groundedness (is it supported by the evidence?) --
            "mean_groundedness": sum(r["groundedness"] for r in records) / len(records) if records else 0.0,
            "mean_unsupported_claim_rate": sum(r["unsupported_claim_rate"] for r in records) / len(records) if records else 0.0,
            # -- dimension 2: faithfulness (does it reflect what influenced SASRec?) --
            "mean_citation_precision": sum(r["citation_precision"] for r in records) / len(records) if records else 0.0,
            # -- dimension 3: synthesis (did it transform the evidence, or just copy it?) --
            # extractiveness/synthesis_score: the quality gate's own optimization target --
            # read mean_coverage/mean_density (Grusky et al. 2018) as the independent,
            # literature-anchored check of whether the gate actually improved synthesis
            "mean_extractiveness": sum(r["extractiveness"] for r in records) / len(records) if records else 0.0,
            "mean_synthesis_score": sum(r["synthesis_score"] for r in records) / len(records) if records else 0.0,
            "mean_coverage": sum(r["coverage"] for r in records) / len(records) if records else 0.0,
            "mean_density": sum(r["density"] for r in records) / len(records) if records else 0.0,
            "pct_high_copy": sum(1 for r in records if r["extractiveness"] > 0.5) / len(records) if records else 0.0,
            # -- quality gate: reported as part of the method, not hidden --
            "first_pass_failure_rate": sum(1 for r in records if r["first_pass_failed"]) / len(records) if records else 0.0,
            "retry_attempted_rate": n_retried / len(records) if records else 0.0,
            "retry_success_rate": (n_retry_passed / n_retried) if n_retried else None,
            # -- dimension 4: does a personalization claim trace back to the
            # user's OWN history, or was it read off target-item evidence instead?
            # Aggregates the per-record has_personalization_claim/
            # unsupported_user_preference_rate fields saved above (NOT a
            # recomputation from influential_item_ids -- that would silently be
            # wrong for retrieval_only_v2, whose "user evidence" is raw history
            # text, not IG-selected items; the per-record fields already used
            # the correct per-variant evidence via variant_guidance_texts/
            # guidance_texts_by_variant).
            "unsupported_user_preference": {
                "unsupported_user_preference_rate": (
                    sum(r["unsupported_user_preference_rate"] for r in records if r["has_personalization_claim"])
                    / sum(1 for r in records if r["has_personalization_claim"])
                ) if any(r["has_personalization_claim"] for r in records) else None,
                "n_with_personalization_claim": sum(1 for r in records if r["has_personalization_claim"]),
                "n_total": len(records),
            },
            **text_metrics,
        }

    summary["faithfulness_counterfactual"] = faithfulness_aggregate

    def _timing_stats(label: str) -> Dict:
        calls = timing[label]
        return {
            f"n_{label}_calls": len(calls),
            f"mean_{label}_time_sec": sum(calls) / len(calls) if calls else None,
            f"total_{label}_time_sec": sum(calls),
        }

    summary["computational_efficiency"] = {
        **_timing_stats("attribution"),
        **_timing_stats("retrieval"),
        **_timing_stats("generation"),
    }

    with open(results_dir / "explanation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    run(cfg)


if __name__ == "__main__":
    main()
