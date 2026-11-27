# file: src/eval/retrieval_diagnostics.py
"""
Retrieval-overlap diagnostics for the attribution-guided vs target-only
(retrieval_only) evidence comparison -- built to answer a specific question
raised while interpreting the retrieval-weight sensitivity null result
(p=0.305 across the full weight range, see configs/beauty_dev_flant5base_w*.yaml):
is attribution guidance failing to improve explanations because the generator
doesn't use the different evidence it's given, or because the two retrieval
conditions never produced meaningfully different evidence to begin with?

Computed directly from already-collected evidence_docs in
explanations_retrieval_only.json / explanations_attribution_retrieval.json --
no new generation or API calls needed, since both files already carry
per-passage item_id, text, and similarity fields from the original run.

  1. Overlap@5: fraction of the top-5 (reviewer_user_id, item_id) passage
     identities shared between the two conditions, per user, averaged.
  2. Mean target similarity: retrieval_only's stored "score" field IS the
     raw target-cosine-similarity in the unguided branch of
     EvidenceRetriever.retrieve() (src/explain/retrieval.py) -- directly
     comparable to attribution_retrieval's "target_sim" field.
  3. Evidence diversity: unique item_ids among the top-5 passages, per
     condition (low diversity = repeated reviews of the same one or two
     items dominating the slate).
  4. Target-review dominance: fraction of the top-5 passages whose item_id
     equals the recommended target_item_id -- i.e. "evidence about the
     target" rather than "evidence connecting history to target".
  5. History relevance: attribution_retrieval's real embedding-cosine
     history_sim (stored directly) vs. a LEXICAL-OVERLAP PROXY for
     retrieval_only (retrieval_only was never scored against history, and
     recomputing the real SentenceTransformer similarity needs the encoder
     model; the proxy approximates it via content-word overlap against the
     user's influential-item titles, reusing src/eval/groundedness.py's
     tokenizer). The two numbers are not the same metric and are reported
     side by side only as a directional check, not a controlled comparison.

Finding on the n=100 gpt-4o-mini run (see results/amazon_beauty_dev_openai/
retrieval_diagnostics.json): Overlap@5=0.712, target-review dominance
0.862 (retrieval_only) / 0.832 (attribution_retrieval). Traced to
src/explain/retrieval.py's FAISS candidate-pool fetch, which searches by
target-embedding similarity ALONE regardless of whether history_query is
given -- history-guided reranking only reorders within that already
target-anchored pool of `candidate_pool` (default 50) passages, and can
never surface evidence about influential-history items that aren't already
target-similar. This is a concrete, code-level explanation for why the
retrieval-weight sensitivity sweep was flat: no reweighting of a reranking
step can compensate for a candidate pool that was never diversified in the
first place.

Usage:
    python -m src.eval.retrieval_diagnostics --results-dir results/amazon_beauty_dev_openai
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from src.eval.groundedness import _content_words


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def run(results_dir: str) -> Dict:
    base = Path(results_dir)
    ro = {r["user_id"]: r for r in json.load(open(base / "explanations_retrieval_only.json"))}
    ar = {r["user_id"]: r for r in json.load(open(base / "explanations_attribution_retrieval.json"))}
    titles_path = base / "item_titles.json"
    titles = json.load(open(titles_path)) if titles_path.exists() else {}

    users = [u for u in ro if u in ar]

    overlaps: List[float] = []
    ro_divs, ar_divs, ro_dom, ar_dom = [], [], [], []
    ro_target_sims, ar_target_sims = [], []
    ro_hist_lexsims, ar_hist_sims = [], []

    for uid in users:
        r_ro, r_ar = ro[uid], ar[uid]
        target_id = r_ro["target_item_id"]
        ro_docs = r_ro["evidence_docs"][:5]
        ar_docs = r_ar["evidence_docs"][:5]

        ro_passage_ids = [(d.get("user_id"), d.get("item_id")) for d in ro_docs]
        ar_passage_ids = [(d.get("user_id"), d.get("item_id")) for d in ar_docs]
        if ro_passage_ids:
            overlaps.append(len(set(ro_passage_ids) & set(ar_passage_ids)) / len(ro_passage_ids))

        ro_item_ids = [d.get("item_id") for d in ro_docs]
        ar_item_ids = [d.get("item_id") for d in ar_docs]
        if ro_item_ids:
            ro_divs.append(len(set(ro_item_ids)) / len(ro_item_ids))
            ro_dom.append(sum(1 for i in ro_item_ids if i == target_id) / len(ro_item_ids))
        if ar_item_ids:
            ar_divs.append(len(set(ar_item_ids)) / len(ar_item_ids))
            ar_dom.append(sum(1 for i in ar_item_ids if i == target_id) / len(ar_item_ids))

        if ro_docs:
            ro_target_sims.extend(d.get("score", 0.0) for d in ro_docs)
        if ar_docs:
            ar_target_sims.extend(d.get("target_sim", 0.0) for d in ar_docs)
            ar_hist_sims.extend(d.get("history_sim", 0.0) for d in ar_docs)

        if titles:
            influential_titles = [titles.get(i, "") for i in r_ro.get("influential_item_ids", [])]
            hist_words = set()
            for t in influential_titles:
                hist_words.update(_content_words(t))
            if hist_words:
                for d in ro_docs:
                    doc_words = _content_words(d.get("text", ""))
                    if doc_words:
                        ro_hist_lexsims.append(sum(1 for w in doc_words if w in hist_words) / len(doc_words))

    result = {
        "n_users": len(users),
        "overlap_at_5": _mean(overlaps),
        "mean_target_similarity": {"retrieval_only": _mean(ro_target_sims), "attribution_retrieval": _mean(ar_target_sims)},
        "evidence_diversity": {"retrieval_only": _mean(ro_divs), "attribution_retrieval": _mean(ar_divs)},
        "target_review_dominance": {"retrieval_only": _mean(ro_dom), "attribution_retrieval": _mean(ar_dom)},
        "history_relevance": {
            "attribution_retrieval_embedding_cosine": _mean(ar_hist_sims),
            "retrieval_only_lexical_overlap_proxy": _mean(ro_hist_lexsims) if ro_hist_lexsims else None,
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    result = run(args.results_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
