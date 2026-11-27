# file: src/eval/semantic/ig_reference_alignment.py
"""
Analysis B, Experiment 2: IG-reference alignment.

For GPT-4o-mini retrieval_only_v2 vs. attribution_retrieval_v2 (same 100 dev
users), using the frozen Rule-7-judged claims (claims_rule7.jsonl), reports
three outcomes:

  1. Reference coverage: fraction of explanations whose claims explicitly
     identify at least one specific historical interaction -- resolved
     INDEPENDENTLY from the claim text against the user's TRUE historical
     items, not from the judge's cited_item_id (see below for why that
     distinction matters).
  2. IG-reference alignment: among independently-resolved references (any
     personalization claim type -- user_history/user_preference/
     causal_connection), what fraction name an item in IG's top-3
     influential_item_ids?
  3. Explicit attribution alignment (the headline number): restricted to
     claims that are BOTH claim_type == causal_connection AND independently
     resolved. claim_type alone is not enough -- "recommended because it
     suits your skincare interests" is causally typed but does not name a
     specific interaction -- exactly the gap this stricter criterion closes.
     This is the more defensible operationalisation of "the explanation
     explicitly identifies this interaction as relevant to the
     recommendation."

judge-assigned cited_item_id (already stored per claim in claims_rule7.jsonl)
is used ONLY as a secondary cross-check against the independent resolution
below -- never as the primary evidence of what the explanation communicated.
An item the judge found as supporting evidence for a claim's TRUTH is not
necessarily an item the explanation's TEXT actually named.

CRITICAL fairness point, easy to get wrong: resolution is always performed
against the user's FULL TRUE historical items
(evidence_index.raw_history_texts(user_id)), regardless of which variant
generated the explanation being scored. Using evidence_registry.py's
build_evidence_record()'s variant-conditional "user_evidence_record" instead
would be wrong here -- for attribution_retrieval variants that field is
restricted to ONLY the 3 IG-selected items, which would trivially inflate
attribution_retrieval's alignment rate by construction (anything that
resolves against a 3-item pool must be one of those 3 items). Both variants
are always resolved against the identical, full candidate pool.

The independent resolver (resolve_claim_to_item) is a simple, auditable
lexical-anchor match: a claim resolves to the one historical item whose
title contributes a non-generic token the claim text also contains, provided
exactly one historical item matches (zero or multiple matches -> unresolved,
not guessed). This is not claimed to have perfect precision -- a stratified
sample of its resolutions is written to --validation_sample_output for
manual labeling, per the explicit acceptance criteria ("manually validate a
sample of item-reference mappings").

Reported CIs are paired bootstrap over users (same resampling machinery as
paired_statistical_comparison.py, reused directly rather than reimplemented)
-- but unlike Analysis A's primary comparison, these three outcomes are
descriptive/exploratory (a necessary precondition check, not a confirmatory
hypothesis test), so no Holm family is declared here.

Needs the real processed CSV via EvidenceIndex -- runs on SageMaker, same as
every script needing the dataset/model artifacts. Does NOT need
OPENAI_API_KEY (no new LLM calls -- only reads the already-judged
claims_rule7.jsonl).

Usage:
    python -m src.eval.semantic.ig_reference_alignment \\
        --claims results/semantic_eval/claims_rule7.jsonl \\
        --config configs/beauty_dev.yaml \\
        --output results/ig_audit/ig_reference_alignment.json \\
        --validation_sample_output results/ig_audit/ig_reference_alignment_validation_sample.csv \\
        --validation_sample_n 50
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import yaml

from src.eval.semantic.paired_statistical_comparison import _percentile, exact_mcnemar_p

# Duplicated (not imported) from run_claim_evaluation.py's RESULT_PATHS, same
# reason ig_attribution_audit.py duplicates load_model() rather than
# importing it: run_claim_evaluation.py -> evidence_registry.py ->
# generate_explanations.py pulls in the full LLM-generator stack
# (transformers etc.), an unrelated and much heavier dependency this script
# (and any local-only testing of it) has no need for. EvidenceIndex itself
# is imported lazily inside main() for the same reason -- everything above
# that point (the resolver, aggregation, and bootstrap logic) is testable
# without ever touching that import chain.
RESULT_PATHS_SUBSET = {
    ("gpt-4o-mini", "retrieval_only", "v2", "beauty"): "results/amazon_beauty_dev_openai_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("gpt-4o-mini", "attribution_retrieval", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2/explanations_attribution_retrieval_v2.json",
    # Ablation conditions C/D/"B+direction" (B itself is the row above,
    # unchanged by the ablation -- no new entry needed for it).
    ("gpt-4o-mini", "attribution_retrieval_top10", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_top10/explanations_attribution_retrieval_v2_top10.json",
    ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_top10_directional/explanations_attribution_retrieval_v2_top10_directional.json",
    ("gpt-4o-mini", "attribution_retrieval_directional", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_directional/explanations_attribution_retrieval_v2_directional.json",

    # Yelp (second dataset) -- same five arms, see
    # run_claim_evaluation.py's RESULT_PATHS for the identical dataset-
    # disambiguation reasoning (Yelp reuses the exact same (model, variant,
    # version) strings as Beauty, so a 4th field is required to avoid key
    # collisions, not optional).
    ("gpt-4o-mini", "retrieval_only", "v2", "yelp"): "results/yelp_dev_openai_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("gpt-4o-mini", "attribution_retrieval", "v2", "yelp"): "results/yelp_dev_openai_v2/explanations_attribution_retrieval_v2.json",
    ("gpt-4o-mini", "attribution_retrieval_top10", "v2", "yelp"): "results/yelp_dev_openai_v2_top10/explanations_attribution_retrieval_v2_top10.json",
    ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2", "yelp"): "results/yelp_dev_openai_v2_top10_directional/explanations_attribution_retrieval_v2_top10_directional.json",
    ("gpt-4o-mini", "attribution_retrieval_directional", "v2", "yelp"): "results/yelp_dev_openai_v2_directional/explanations_attribution_retrieval_v2_directional.json",

    # Matched evidence-count controls (recent_3/recent_10) -- see
    # run_claim_evaluation.py's RESULT_PATHS for the full rationale. Needed
    # here too since this dict is deliberately duplicated, not imported
    # (see module docstring), so load_records() for recent_3/recent_10
    # would otherwise KeyError.
    ("gpt-4o-mini", "recent_3", "v2", "beauty"): "results/amazon_beauty_dev_openai_recent3/explanations_recent_3.json",
    ("gpt-4o-mini", "recent_10", "v2", "beauty"): "results/amazon_beauty_dev_openai_recent10/explanations_recent_10.json",
    ("gpt-4o-mini", "recent_3", "v2", "yelp"): "results/yelp_dev_openai_recent3/explanations_recent_3.json",
    ("gpt-4o-mini", "recent_10", "v2", "yelp"): "results/yelp_dev_openai_recent10/explanations_recent_10.json",
}

# The three NEW ablation arms needing fresh Experiment 4 classification --
# retrieval_only_v2 and attribution_retrieval_v2 (B) are untouched by the
# ablation and already have a full independent human audit
# (experiment4_REVALIDATED_HUMAN_INDEPENDENT_AUDIT.csv); re-exporting them
# would be wasted effort and a risk of silently drifting from that frozen
# result.
ABLATION_ARMS = [
    ("gpt-4o-mini", "attribution_retrieval_top10", "v2"),
    ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2"),
    ("gpt-4o-mini", "attribution_retrieval_directional", "v2"),
]

PERSONALIZATION_CLAIM_TYPES = {"user_history", "user_preference", "causal_connection"}
PRIMARY_MODEL = "gpt-4o-mini"
ARM_A = (PRIMARY_MODEL, "retrieval_only", "v2")
ARM_B = (PRIMARY_MODEL, "attribution_retrieval", "v2")
RAW_HISTORY_K = 20  # how much of each user's true history to resolve claims against -- generous on purpose, not just the last few interactions
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 20261019

# Hand-curated stoplist of generic/category/marketing words that must NOT be
# usable alone as a resolving anchor -- without this, nearly every claim
# would spuriously "resolve" against nearly every item (e.g. "shampoo"
# appears in half a beauty user's history).
GENERIC_TERMS = {
    "shampoo", "conditioner", "cream", "lotion", "serum", "oil", "gel", "wash", "soap", "spray", "mask",
    "skin", "hair", "face", "body", "beauty", "care", "personal", "product", "products", "set", "kit", "pack", "size",
    "oz", "free", "for", "and", "with", "the", "a", "an", "of", "to", "in", "on", "your", "you", "helps", "help",
    "color", "colour", "colors", "colours", "formula", "natural", "vegan", "cruelty", "paraben", "parabens",
    "silicone", "silicones", "moisturizing", "moisturizer", "moisturiser", "treatment", "daily", "all", "new",
    "best", "original", "professional", "salon", "gentle", "sensitive", "dry", "oily", "combination", "types",
    "type", "use", "using", "made", "scent", "fragrance", "smell", "bottle", "value", "bundle", "supply", "ounce",
    "ounces", "ml", "inch", "inches", "non", "men", "women", "unisex", "travel", "full", "mini", "extra",
    "strength", "advanced", "trendy", "routine", "lip", "balm", "brush",
    # general English stopwords/function words -- titles are short now, but
    # this is defense-in-depth against exactly the false-match pattern
    # discovered by direct inspection (matched_token values like
    # "this"/"out"/"has"/"because"/"may" were common words, not product
    # identifiers, when distinctive_tokens() was mistakenly operating over
    # full multi-paragraph descriptions; see load_item_titles).
    "is", "are", "was", "were", "has", "have", "had", "will", "would", "may", "might", "can", "could", "should",
    "this", "that", "these", "those", "it", "its", "they", "them", "their", "out", "up", "down", "over", "under",
    "again", "once", "here", "there", "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "too", "very", "just", "from", "by", "at", "as", "because", "find", "finding",
    "useful", "enhancing", "connection", "indicates", "indicate", "recommended", "item", "overall", "engagement",
    "engaged", "previously", "interacted", "characteristics", "align", "aligns", "draws", "complements", "focus",
}


def load_item_titles(processed_csv: str) -> Dict[str, str]:
    """Real, SHORT item titles, read directly from the processed CSV's
    item_title column -- bypasses src/generate_explanations.py's
    item_text_lookup() (used by evidence_registry.EvidenceIndex.item_text())
    entirely, since that function concatenates item_title with item_meta
    (`f"{item_title}. {item_meta}"`, NO "title:"/"metadata:" labels at all).
    This resolver originally assumed a differently-formatted field (the
    "title: X. metadata: Y. review: Z" structure used elsewhere, e.g.
    evidence_docs -- built by a separate code path for retrieved review
    text) had a reliable truncation point here too. It does not: item_meta
    can be a full multi-paragraph product description with no delimiter,
    confirmed by direct inspection of a causal_detail_output export --
    "titles" up to 4205 characters, with matched_token values like
    "has"/"out"/"this"/"because"/"personal": common English/category-
    boilerplate words from marketing copy, not product identifiers. Reading
    item_title directly, independent of item_meta, fixes this.
    """
    from src.data.sequence import load_sequences
    df = load_sequences(processed_csv)
    return {item_id: str(group.iloc[0].get("item_title", "") or "") for item_id, group in df.groupby("item_id")}


def distinctive_tokens(title: str) -> Set[str]:
    words = re.findall(r"[a-zA-Z]+", title.lower())
    return {w for w in words if len(w) >= 3 and w not in GENERIC_TERMS}


def build_user_item_tokens(item_ids: List[str], item_titles: Dict[str, str]) -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for item_id in item_ids:
        if not item_id:
            continue
        toks = distinctive_tokens(item_titles.get(item_id, ""))
        if toks:
            out[item_id] = toks
    return out


def uniquely_resolvable_items(item_tokens: Dict[str, Set[str]]) -> Set[str]:
    """The correct basis for resolvable_pool_size/b_u: having >=1
    non-generic token (build_user_item_tokens's criterion) is
    NOT sufficient for an item to be genuinely resolvable -- if every one of
    its tokens is also present on some OTHER item in the same pool, no claim
    wording could ever resolve to it alone (any subset of its tokens a claim
    might mention would also match whichever other item(s) share them,
    making the match ambiguous by construction, never a unique resolution).
    An item only counts here if it has at least one PRIVATE token -- one
    that appears on no other item in this same user's pool. This is a
    structural property of the pool itself, computed independent of any
    specific claim text (consistent with the requirement that pool size
    must not depend on the observed claim).
    """
    resolvable = set()
    for item_id, toks in item_tokens.items():
        other_tokens: Set[str] = set()
        for other_id, other_toks in item_tokens.items():
            if other_id != item_id:
                other_tokens |= other_toks
        if toks - other_tokens:
            resolvable.add(item_id)
    return resolvable


def resolve_claim_to_item_detailed(claim_text: str, item_tokens: Dict[str, Set[str]]) -> Dict:
    """Richer version of the resolver: also reports WHICH token(s) triggered
    a match, and distinguishes "zero candidates matched" from "multiple
    candidates matched" (both collapse to "unresolved" for the aggregate
    statistics, but the distinction matters when inspecting why a specific
    claim did or didn't resolve -- see build_causal_detail_rows).
    """
    claim_words = set(re.findall(r"[a-zA-Z]+", claim_text.lower()))
    matches = {item_id: (toks & claim_words) for item_id, toks in item_tokens.items() if toks & claim_words}
    if len(matches) == 1:
        item_id, matched = next(iter(matches.items()))
        return {"resolved_item_id": item_id, "matched_tokens": sorted(matched), "ambiguous": False,
                "all_candidate_matches": {k: sorted(v) for k, v in matches.items()}}
    return {"resolved_item_id": None, "matched_tokens": [], "ambiguous": len(matches) > 1,
            "all_candidate_matches": {k: sorted(v) for k, v in matches.items()}}


def resolve_claim_to_item(claim_text: str, item_tokens: Dict[str, Set[str]]) -> Optional[str]:
    """Returns the single historical item_id the claim text distinctively
    references, or None if zero or more than one item matches -- ambiguous
    claims are left unresolved, never guessed. Thin wrapper around
    resolve_claim_to_item_detailed() so the matching logic is never
    duplicated/able to drift between the two.
    """
    return resolve_claim_to_item_detailed(claim_text, item_tokens)["resolved_item_id"]


def compute_b_u(resolvable_item_ids: List[str], influential_ids: List[str]) -> Optional[float]:
    """Chance-adjusted diagnostic baseline b_u = |R_u intersect I_u| / |R_u|:
    the probability a UNIFORMLY RANDOM item from this user's resolvable pool
    would land in IG's top-3, purely from pool composition. NOT claimed to
    be the true chance probability a real explanation would reference an
    IG-aligned item (explanations may preferentially reference particular
    kinds of items) -- a diagnostic for whether the observed alignment rate
    has any room to be informative at all, not a null-hypothesis model.
    None (undefined) if the user has no resolvable items at all.
    """
    if not resolvable_item_ids:
        return None
    overlap = len(set(resolvable_item_ids) & set(influential_ids))
    return overlap / len(resolvable_item_ids)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_claims_for_arm(path: str, arm: Tuple[str, str, str]) -> Dict[str, List[Dict]]:
    """Returns {user_id: [claim dict, ...]} for exactly this (model, variant, version)."""
    model, variant, version = arm
    by_user: Dict[str, List[Dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["status"] != "ok" or (r["model"], r["variant"], r["version"]) != arm:
                continue
            by_user[r["user_id"]].append(r)
    return by_user


def load_records(arm: Tuple[str, str, str], dataset: str = "beauty") -> Dict[str, Dict]:
    """dataset defaults to "beauty" so every existing call site (including
    this module's own ARM_A/ARM_B usage below) keeps working unchanged --
    only a caller building a Yelp export needs to pass dataset="yelp"
    explicitly. See RESULT_PATHS_SUBSET's comment for why this 4th field
    exists at all."""
    path = RESULT_PATHS_SUBSET[(*arm, dataset)]
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    return {r["user_id"]: r for r in records}


# ---------------------------------------------------------------------------
# Per-user-per-arm resolution
# ---------------------------------------------------------------------------

def process_user(claims: List[Dict], influential_ids: List[str], item_tokens: Dict[str, Set[str]], candidate_pool_size: int) -> Dict:
    personalization_claims = [c for c in claims if c["claim_type"] in PERSONALIZATION_CLAIM_TYPES]
    resolved = []
    for c in personalization_claims:
        resolved_item = resolve_claim_to_item(c["claim_text"], item_tokens)
        resolved.append({
            "claim_text": c["claim_text"], "claim_type": c["claim_type"],
            "resolved_item_id": resolved_item,
            "cited_item_id": c.get("cited_item_id"),
            "ig_aligned": (resolved_item in influential_ids) if resolved_item is not None else None,
        })
    any_resolved = [r for r in resolved if r["resolved_item_id"] is not None]
    causal_resolved = [r for r in any_resolved if r["claim_type"] == "causal_connection"]
    # resolvable_item_ids/candidate_pool_size are computed from item TITLES
    # only (build_user_item_tokens never looks at claim text) -- a fixed
    # per-user baseline, not something that depends on which claim is being
    # scored, per the explicit requirement that the pool size must not be
    # claim-dependent.
    resolvable_item_ids = sorted(uniquely_resolvable_items(item_tokens))
    return {
        "n_personalization_claims": len(personalization_claims),
        "has_reference": len(any_resolved) > 0,
        "resolved_claims": any_resolved,
        "causal_resolved_claims": causal_resolved,
        "candidate_pool_size": candidate_pool_size,
        "resolvable_item_ids": resolvable_item_ids,
        "resolvable_pool_size": len(resolvable_item_ids),
        "influential_ids": list(influential_ids),
        "b_u": compute_b_u(resolvable_item_ids, influential_ids),
    }


def process_arm(arm: Tuple[str, str, str], claims_by_user: Dict[str, List[Dict]], records: Dict[str, Dict], evidence_index: EvidenceIndex, item_titles: Dict[str, str]) -> Dict[str, Dict]:
    out = {}
    for user_id, claims in claims_by_user.items():
        record = records.get(user_id)
        if record is None:
            continue
        influential_ids = record.get("influential_item_ids", [])
        history_items = evidence_index.raw_history_texts(user_id, k=RAW_HISTORY_K)
        item_ids = [it["item_id"] for it in history_items if it.get("item_id")]
        item_tokens = build_user_item_tokens(item_ids, item_titles)
        out[user_id] = process_user(claims, influential_ids, item_tokens, candidate_pool_size=len(history_items))
    return out


# ---------------------------------------------------------------------------
# Exhaustive causal-claim detail (both resolved and UNresolved claims) --
# built for direct inspection, not aggregate statistics. Re-derives
# history_items/item_tokens per user rather than reusing process_arm's
# output, since process_user only tracks RESOLVED claims in its
# resolved_claims/causal_resolved_claims lists -- the unresolved causal
# claims (needed to check whether RESOLUTION RATE itself differs between
# arms) are never retained there.
# ---------------------------------------------------------------------------

def build_causal_detail_rows(arm_name: str, claims_by_user: Dict[str, List[Dict]], records: Dict[str, Dict], evidence_index: EvidenceIndex, item_titles: Dict[str, str]) -> List[Dict]:
    rows = []
    for user_id, claims in claims_by_user.items():
        record = records.get(user_id)
        if record is None:
            continue
        target_item_id = record.get("target_item_id")
        target_item_title = item_titles.get(target_item_id, "")
        # The concrete safeguard against the Sorbus-class error: causal
        # claims routinely restate the RECOMMENDED item's own name ("The
        # [Target Product] aligns with..."), which a reviewer scanning for
        # lexical overlap against the historical-items list can mistake for
        # a historical reference if the target happens to share a generic
        # category word (e.g. "clear"/"cosmetic") with some unrelated
        # historical item. Flagging whenever the claim text itself contains
        # one of the TARGET item's own distinctive tokens makes this
        # confusion visible rather than silent.
        target_tokens = distinctive_tokens(target_item_title)
        influential_ids = record.get("influential_item_ids", [])
        history_items = evidence_index.raw_history_texts(user_id, k=RAW_HISTORY_K)
        item_ids = [it["item_id"] for it in history_items if it.get("item_id")]
        item_tokens = build_user_item_tokens(item_ids, item_titles)
        candidate_pool_size = len(history_items)
        resolvable_item_ids = sorted(uniquely_resolvable_items(item_tokens))
        resolvable_pool_size = len(resolvable_item_ids)
        ig_top3_in_resolvable_pool = len(set(resolvable_item_ids) & set(influential_ids))
        b_u = compute_b_u(resolvable_item_ids, influential_ids)

        causal_claims = [c for c in claims if c["claim_type"] == "causal_connection"]
        for c in causal_claims:
            det = resolve_claim_to_item_detailed(c["claim_text"], item_tokens)
            resolved_item_id = det["resolved_item_id"]
            if resolved_item_id is not None:
                match_method = "lexical_anchor_unique_token"
            elif det["ambiguous"]:
                match_method = "unresolved_ambiguous_token_match"
            else:
                match_method = "unresolved_no_candidate_token_match"
            claim_words = set(re.findall(r"[a-zA-Z]+", c["claim_text"].lower()))
            claim_names_target_item = bool(target_tokens & claim_words)
            rows.append({
                "user_id": user_id, "arm": arm_name, "target_item_id": target_item_id,
                "target_item_title": target_item_title, "claim_names_target_item": claim_names_target_item,
                "claim_text": c["claim_text"], "claim_type": c["claim_type"],
                "resolved_item_id": resolved_item_id or "",
                "resolved_item_title": item_titles.get(resolved_item_id, "") if resolved_item_id else "",
                "matched_token": ",".join(det["matched_tokens"]) if det["matched_tokens"] else "",
                "match_method": match_method,
                "candidate_pool_size": candidate_pool_size,
                "resolvable_pool_size": resolvable_pool_size,
                "ig_top3_item_ids": ",".join(influential_ids),
                "ig_top3_in_resolvable_pool": ig_top3_in_resolvable_pool,
                "b_u": b_u if b_u is not None else "",
                "aligned_with_ig": (resolved_item_id in influential_ids) if resolved_item_id else "",
                "judge_cited_item_id": c.get("cited_item_id") or "",
                "resolution_ambiguous": det["ambiguous"],
                "human_classification": "", "notes": "",
            })
    return rows


# ---------------------------------------------------------------------------
# Aggregation + paired bootstrap
# ---------------------------------------------------------------------------

def pooled_alignment_rate(per_user: Dict[str, Dict], key: str) -> Tuple[Optional[float], int]:
    """key: 'resolved_claims' (any personalization type) or 'causal_resolved_claims'."""
    flags = [r["ig_aligned"] for u in per_user.values() for r in u[key]]
    if not flags:
        return None, 0
    return sum(flags) / len(flags), len(flags)


def coverage_rate(per_user: Dict[str, Dict], users: List[str], coverage_fn=None) -> float:
    coverage_fn = coverage_fn or (lambda u: bool(u.get("has_reference")))
    return sum(1 for u in users if coverage_fn(per_user.get(u, {}))) / len(users)


def bootstrap_paired_rate_diff(per_user_a: Dict[str, Dict], per_user_b: Dict[str, Dict], users: List[str], key: str, n_bootstrap: int, seed: int) -> Dict:
    rng = random.Random(seed)
    diffs = []
    n_undefined = 0
    for _ in range(n_bootstrap):
        draw = rng.choices(users, k=len(users))
        fa = [r["ig_aligned"] for u in draw for r in per_user_a.get(u, {}).get(key, [])]
        fb = [r["ig_aligned"] for u in draw for r in per_user_b.get(u, {}).get(key, [])]
        ra = sum(fa) / len(fa) if fa else None
        rb = sum(fb) / len(fb) if fb else None
        if ra is None or rb is None:
            n_undefined += 1
        else:
            diffs.append(rb - ra)
    if not diffs:
        return {"ci_low": None, "ci_high": None, "n_valid_resamples": 0, "n_undefined_resamples": n_undefined}
    s = sorted(diffs)
    return {
        "ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5),
        "n_valid_resamples": len(diffs), "n_undefined_resamples": n_undefined,
    }


def _has_any_reference(u: Dict) -> bool:
    return bool(u.get("has_reference"))


def _has_causal_reference(u: Dict) -> bool:
    return bool(u.get("causal_resolved_claims"))


def bootstrap_paired_coverage_diff(per_user_a: Dict[str, Dict], per_user_b: Dict[str, Dict], users: List[str], n_bootstrap: int, seed: int, coverage_fn=_has_any_reference) -> Dict:
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_bootstrap):
        draw = rng.choices(users, k=len(users))
        cov_a = sum(1 for u in draw if coverage_fn(per_user_a.get(u, {}))) / len(draw)
        cov_b = sum(1 for u in draw if coverage_fn(per_user_b.get(u, {}))) / len(draw)
        diffs.append(cov_b - cov_a)
    s = sorted(diffs)
    return {"ci_low": _percentile(s, 2.5), "ci_high": _percentile(s, 97.5), "n_valid_resamples": len(diffs)}


def mcnemar_coverage(per_user_a: Dict[str, Dict], per_user_b: Dict[str, Dict], users: List[str], coverage_fn=_has_any_reference) -> Dict:
    both = neither = only_a = only_b = 0
    for u in users:
        fa = coverage_fn(per_user_a.get(u, {}))
        fb = coverage_fn(per_user_b.get(u, {}))
        if fa and fb:
            both += 1
        elif fa and not fb:
            only_a += 1
        elif fb and not fa:
            only_b += 1
        else:
            neither += 1
    return {
        "both": both, "neither": neither, "arm_a_only": only_a, "arm_b_only": only_b,
        "p_exact_mcnemar": exact_mcnemar_p(b=only_b, c=only_a),
    }


def bu_distribution(per_user_a: Dict[str, Dict], per_user_b: Dict[str, Dict], users: List[str]) -> Dict:
    """Reports the distribution of the chance-adjusted baseline b_u
    SEPARATELY from the observed alignment rate -- if b_u is itself close to
    1.0 for most users, a near-ceiling observed alignment rate carries
    little information regardless of which arm it's measured on. Also
    cross-checks that arm A and arm B agree on resolvable_item_ids/
    influential_ids for the same user (they should -- both are derived from
    the user's TRUE history/IG output, not anything variant-specific), since
    a mismatch here would indicate a bug, not a real difference between arms.
    """
    values = []
    n_undefined = 0
    n_mismatch = 0
    for u in users:
        a, b = per_user_a.get(u, {}), per_user_b.get(u, {})
        if a.get("resolvable_item_ids") != b.get("resolvable_item_ids") or a.get("influential_ids") != b.get("influential_ids"):
            n_mismatch += 1
        bu = a.get("b_u")
        if bu is None:
            n_undefined += 1
        else:
            values.append(bu)
    if not values:
        return {"n_users_with_defined_bu": 0, "n_users_with_undefined_bu": n_undefined, "n_users_arm_mismatch": n_mismatch}
    s = sorted(values)
    return {
        "mean": sum(values) / len(values), "median": _percentile(s, 50),
        "min": s[0], "max": s[-1],
        "fraction_at_1.0": sum(1 for v in values if v == 1.0) / len(values),
        "fraction_at_0.0": sum(1 for v in values if v == 0.0) / len(values),
        "n_users_with_defined_bu": len(values), "n_users_with_undefined_bu": n_undefined,
        "n_users_arm_mismatch": n_mismatch,
    }


# ---------------------------------------------------------------------------
# Manual validation sample
# ---------------------------------------------------------------------------

def write_validation_sample(per_user_a: Dict[str, Dict], per_user_b: Dict[str, Dict], arm_a: Tuple[str, str, str], arm_b: Tuple[str, str, str], n: int, output: str, seed: int = 307) -> None:
    rows = []
    for arm_name, per_user in (("retrieval_only_v2", per_user_a), ("attribution_retrieval_v2", per_user_b)):
        for user_id, u in per_user.items():
            for r in u["resolved_claims"]:
                rows.append({
                    "arm": arm_name, "user_id": user_id,
                    "claim_text": r["claim_text"], "claim_type": r["claim_type"],
                    "resolved_item_id": r["resolved_item_id"], "cited_item_id": r["cited_item_id"] or "",
                    "resolver_judge_agree": (r["resolved_item_id"] == r["cited_item_id"]) if r["cited_item_id"] else "",
                    "ig_aligned": r["ig_aligned"],
                    "human_correct": "", "notes": "",
                })
    rng = random.Random(seed)
    rng.shuffle(rows)
    # stratify lightly by (arm, claim_type) so the sample isn't dominated by one bucket
    strata: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for row in rows:
        strata[(row["arm"], row["claim_type"])].append(row)
    sample = []
    keys = list(strata.keys())
    i = 0
    while len(sample) < n and any(strata[k] for k in keys):
        k = keys[i % len(keys)]
        if strata[k]:
            sample.append(strata[k].pop())
        i += 1
    rng.shuffle(sample)

    fieldnames = ["arm", "user_id", "claim_text", "claim_type", "resolved_item_id", "cited_item_id",
                  "resolver_judge_agree", "ig_aligned", "human_correct", "notes"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sample:
            writer.writerow(row)
    print(f"Wrote {len(sample)} resolved claims to {output} for manual validation "
          f"(fill in human_correct: true/false -- does resolved_item_id genuinely match what the claim text names?)")


def build_semantic_validation_rows(arm_name: str, claims_by_user: Dict[str, List[Dict]], records: Dict[str, Dict], evidence_index: EvidenceIndex, item_titles: Dict[str, str]) -> List[Dict]:
    """Every UNRESOLVED causal_connection claim, for blinded human re-
    assessment: can a specific historical interaction be identified from the
    claim text, the full explanation text, and the user's real history --
    via paraphrase, abbreviation, or partial brand name the strict lexical
    resolver can't catch -- even though the automated resolver found no
    unique match? Deliberately excludes every signal the automated RESOLVER
    computed (resolved_item_id -- always None here anyway, cited_item_id,
    influential_item_ids, candidate/resolvable pool sizes, b_u) so the human
    assessment is not anchored on IG rankings, judge citations, or
    counterfactual scores, per the explicit blinding requirement. The
    target/recommended item's identity is NOT withheld, though -- that is
    objective ground truth the pipeline already determined (which item was
    actually recommended), not an inference to stay blind to, and omitting
    it is precisely what caused a real labeling error on review: a causal
    claim restating the RECOMMENDED item's own name was mistaken for a
    historical reference, because the reviewer had no way to tell the two
    apart. Showing target_item_title explicitly (plus a
    claim_names_target_item flag) prevents that specific confusion from
    recurring. This is a check on explanation traceability, not a re-run of
    the alignment question. Uses resolve_claim_to_item ONLY to decide which
    claims are unresolved (to filter); that verdict is never written to the
    output row.
    """
    rows = []
    for user_id, claims in claims_by_user.items():
        record = records.get(user_id)
        if record is None:
            continue
        causal_claims = [c for c in claims if c["claim_type"] == "causal_connection"]
        if not causal_claims:
            continue
        target_item_id = record.get("target_item_id")
        target_item_title = item_titles.get(target_item_id, "")
        target_tokens = distinctive_tokens(target_item_title)
        history_items = evidence_index.raw_history_texts(user_id, k=RAW_HISTORY_K)
        item_ids = [it["item_id"] for it in history_items if it.get("item_id")]
        item_tokens = build_user_item_tokens(item_ids, item_titles)
        history_listing = " | ".join(
            f"{it['item_id']}: {it.get('text', '')[:120]}" for it in history_items if it.get("item_id")
        )
        explanation_text = record.get("explanation", "")
        for c in causal_claims:
            resolved_item_id = resolve_claim_to_item(c["claim_text"], item_tokens)
            if resolved_item_id is not None:
                continue  # already resolved by the automated pipeline -- not in scope for this check
            claim_words = set(re.findall(r"[a-zA-Z]+", c["claim_text"].lower()))
            claim_names_target_item = bool(target_tokens & claim_words)
            rows.append({
                "user_id": user_id, "arm": arm_name,
                "target_item_id": target_item_id, "target_item_title": target_item_title,
                "claim_names_target_item": claim_names_target_item,
                "claim_text": c["claim_text"], "explanation_text": explanation_text,
                "historical_items": history_listing,
                "identifiable_item_id": "", "human_notes": "",
            })
    return rows


def write_semantic_validation_sample(unresolved_claims: List[Dict], output: str, n: Optional[int] = None, seed: int = 401) -> None:
    rng = random.Random(seed)
    rows = list(unresolved_claims)
    rng.shuffle(rows)
    if n is not None:
        rows = rows[:n]
    fieldnames = ["user_id", "arm", "target_item_id", "target_item_title", "claim_names_target_item",
                  "claim_text", "explanation_text", "historical_items",
                  "identifiable_item_id", "human_notes"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote {len(rows)} unresolved causal_connection claims to {output} for blinded semantic validation.")
    print("For each row: read claim_text + explanation_text + historical_items. target_item_title is shown so you "
          "can tell apart a claim naming the RECOMMENDED item (not traceable to history) from one naming a "
          "historical interaction -- claim_names_target_item=True is a hint the claim may be describing the "
          "recommendation itself, not history (verify before accepting it as a historical reference either way). "
          "NO automated resolver/IG/score signal is shown. If a specific HISTORICAL item is genuinely identifiable "
          "-- via paraphrase, abbreviation, or partial name the lexical resolver missed -- fill in its item_id "
          "under identifiable_item_id; otherwise leave blank. Use human_notes for anything ambiguous or borderline.")


def write_causal_detail_csv(rows: List[Dict], output: str) -> None:
    fieldnames = ["user_id", "arm", "target_item_id", "target_item_title", "claim_names_target_item",
                  "claim_text", "claim_type",
                  "resolved_item_id", "resolved_item_title", "matched_token", "match_method",
                  "candidate_pool_size", "resolvable_pool_size", "ig_top3_item_ids", "ig_top3_in_resolvable_pool",
                  "b_u", "aligned_with_ig", "judge_cited_item_id", "resolution_ambiguous",
                  "human_classification", "notes"]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    n_causal_connection = len(rows)
    n_resolved = sum(1 for r in rows if r["resolved_item_id"])
    print(f"Wrote {n_causal_connection} causal_connection claims ({n_resolved} resolved, "
          f"{n_causal_connection - n_resolved} unresolved) to {output} for exhaustive inspection. "
          f"human_classification: fill in one of valid_non_ig_reference / incorrect_resolution / "
          f"ambiguous_reference / unsupported_reference for each row worth a closer look "
          f"(aligned_with_ig=False or resolution_ambiguous=True especially).")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--validation_sample_output", default=None)
    parser.add_argument("--validation_sample_n", type=int, default=50)
    parser.add_argument("--causal_detail_output", default=None,
                         help="writes EVERY causal_connection claim (resolved and unresolved, both arms) with full "
                              "resolution detail, pool-size baselines, and a blank human_classification column for "
                              "exhaustive manual inspection -- see module docstring")
    parser.add_argument("--semantic_validation_sample_output", default=None,
                         help="writes every UNRESOLVED causal_connection claim, both arms, for BLINDED human "
                              "re-assessment -- no resolver/IG/score signal shown, only claim_text + "
                              "explanation_text + the user's real historical items. Checks whether low resolution "
                              "coverage reflects genuinely vague explanations or a resolver that misses legitimate "
                              "paraphrased references.")
    parser.add_argument("--semantic_validation_sample_n", type=int, default=None,
                         help="cap the sample size (default: all unresolved causal claims)")
    parser.add_argument("--n_bootstrap", type=int, default=N_BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--dataset", default="beauty",
                         help="which dataset's RESULT_PATHS_SUBSET entries to load ARM_A/ARM_B's explanations "
                              "from (4th field, same reasoning as rejudge_claims.py's --dataset). Default "
                              "'beauty' preserves every prior invocation of this script unchanged; pass "
                              "--dataset yelp for the Yelp arm.")
    args = parser.parse_args()

    from src.eval.semantic.evidence_registry import EvidenceIndex  # lazy -- see RESULT_PATHS_SUBSET comment above

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evidence_index = EvidenceIndex(cfg)
    item_titles = load_item_titles(cfg["dataset"]["processed_csv"])

    records_a = load_records(ARM_A, args.dataset)
    records_b = load_records(ARM_B, args.dataset)
    claims_a = load_claims_for_arm(args.claims, ARM_A)
    claims_b = load_claims_for_arm(args.claims, ARM_B)

    per_user_a = process_arm(ARM_A, claims_a, records_a, evidence_index, item_titles)
    per_user_b = process_arm(ARM_B, claims_b, records_b, evidence_index, item_titles)

    users = sorted(set(records_a) & set(records_b))
    missing_a = set(records_b) - set(records_a)
    missing_b = set(records_a) - set(records_b)
    if missing_a or missing_b:
        print(f"WARNING: {len(missing_a)} users only in arm B's records, {len(missing_b)} only in arm A's -- "
              f"using the {len(users)}-user intersection.")

    rate_resolved_a, n_resolved_a = pooled_alignment_rate(per_user_a, "resolved_claims")
    rate_resolved_b, n_resolved_b = pooled_alignment_rate(per_user_b, "resolved_claims")
    rate_causal_a, n_causal_a = pooled_alignment_rate(per_user_a, "causal_resolved_claims")
    rate_causal_b, n_causal_b = pooled_alignment_rate(per_user_b, "causal_resolved_claims")
    cov_a, cov_b = coverage_rate(per_user_a, users), coverage_rate(per_user_b, users)
    cov_causal_a = coverage_rate(per_user_a, users, _has_causal_reference)
    cov_causal_b = coverage_rate(per_user_b, users, _has_causal_reference)

    boot_resolved = bootstrap_paired_rate_diff(per_user_a, per_user_b, users, "resolved_claims", args.n_bootstrap, args.seed)
    boot_causal = bootstrap_paired_rate_diff(per_user_a, per_user_b, users, "causal_resolved_claims", args.n_bootstrap, args.seed)
    boot_coverage = bootstrap_paired_coverage_diff(per_user_a, per_user_b, users, args.n_bootstrap, args.seed)
    mcnemar = mcnemar_coverage(per_user_a, per_user_b, users)
    # Experiment 4's "traceability evaluation across all 100 users": how
    # often can a generated explanation be connected to a specific
    # historical interaction, restricted to causal_connection claims
    # specifically (the ones Experiment 4 needs) -- same bootstrap/McNemar
    # machinery as the any-type reference_coverage above, just keyed to
    # causal_resolved_claims presence instead of has_reference.
    boot_causal_coverage = bootstrap_paired_coverage_diff(per_user_a, per_user_b, users, args.n_bootstrap, args.seed, _has_causal_reference)
    mcnemar_causal_coverage = mcnemar_coverage(per_user_a, per_user_b, users, _has_causal_reference)

    # Cross-check: among resolved claims where the judge ALSO cited something, how often do they agree?
    def agreement_rate(per_user: Dict[str, Dict]) -> Tuple[Optional[float], int]:
        pairs = [(r["resolved_item_id"], r["cited_item_id"]) for u in per_user.values() for r in u["resolved_claims"] if r["cited_item_id"]]
        if not pairs:
            return None, 0
        return sum(1 for a, b in pairs if a == b) / len(pairs), len(pairs)

    agree_a, n_agree_a = agreement_rate(per_user_a)
    agree_b, n_agree_b = agreement_rate(per_user_b)

    bu = bu_distribution(per_user_a, per_user_b, users)

    # Safeguard: the causal-resolved claims counted above may not represent
    # one claim per distinct user -- some users contribute 0, some >1. Also
    # checks whether RESOLUTION RATE itself (not just alignment-among-
    # resolved) differs between arms, which would confound the 100%-vs-83.9%
    # comparison if the two arms resolve systematically different SUBSETS of
    # their causal claims.
    def causal_claim_stats(claims_by_user: Dict[str, List[Dict]]) -> Tuple[int, set]:
        total = 0
        users_with = set()
        for uid, claims in claims_by_user.items():
            n = sum(1 for c in claims if c["claim_type"] == "causal_connection")
            if n:
                total += n
                users_with.add(uid)
        return total, users_with

    n_causal_total_a, users_causal_a = causal_claim_stats(claims_a)
    n_causal_total_b, users_causal_b = causal_claim_stats(claims_b)

    # Experiment 4 feasibility: its primary comparison requires BOTH variants
    # to have produced a RESOLVED (not just present) causal claim for the
    # same user -- a stricter population than users_causal_a/b above (which
    # only required a causal claim to EXIST, resolved or not). This is the
    # number that determines whether Experiment 4's primary estimate has
    # enough paired users to be worth computing at all.
    users_resolved_causal_a = {u for u, v in per_user_a.items() if v["causal_resolved_claims"]}
    users_resolved_causal_b = {u for u, v in per_user_b.items() if v["causal_resolved_claims"]}
    exp4_eligible_users = sorted(users_resolved_causal_a & users_resolved_causal_b)

    result = {
        "n_users": len(users),
        "reference_coverage": {"retrieval_only_v2": cov_a, "attribution_retrieval_v2": cov_b, **boot_coverage, "mcnemar": mcnemar},
        "causal_traceability_rate": {
            "note": "Experiment 4 traceability evaluation, all 100 users: fraction of explanations with >=1 "
                    "independently-resolved causal_connection reference (a historical interaction the explanation "
                    "can actually be tested against via counterfactual masking) -- NOT restricted to the 7-user "
                    "matched-pair population used for the behavioural-faithfulness comparison.",
            "retrieval_only_v2": cov_causal_a, "attribution_retrieval_v2": cov_causal_b,
            **boot_causal_coverage, "mcnemar": mcnemar_causal_coverage,
        },
        "ig_reference_alignment_pooled_any_type": {
            "retrieval_only_v2": rate_resolved_a, "n_resolved_retrieval_only_v2": n_resolved_a,
            "attribution_retrieval_v2": rate_resolved_b, "n_resolved_attribution_retrieval_v2": n_resolved_b,
            **boot_resolved,
        },
        "explicit_attribution_alignment_pooled_causal_only": {
            "retrieval_only_v2": rate_causal_a, "n_resolved_retrieval_only_v2": n_causal_a,
            "attribution_retrieval_v2": rate_causal_b, "n_resolved_attribution_retrieval_v2": n_causal_b,
            **boot_causal,
        },
        "resolver_vs_judge_cited_item_agreement": {
            "retrieval_only_v2": agree_a, "n_both_present_retrieval_only_v2": n_agree_a,
            "attribution_retrieval_v2": agree_b, "n_both_present_attribution_retrieval_v2": n_agree_b,
        },
        "chance_adjusted_baseline_bu": bu,
        "causal_claim_resolution_rate": {
            "retrieval_only_v2": {"n_total_causal_claims": n_causal_total_a, "n_resolved": n_causal_a,
                                   "resolution_rate": (n_causal_a / n_causal_total_a) if n_causal_total_a else None},
            "attribution_retrieval_v2": {"n_total_causal_claims": n_causal_total_b, "n_resolved": n_causal_b,
                                          "resolution_rate": (n_causal_b / n_causal_total_b) if n_causal_total_b else None},
        },
        "causal_claims_user_overlap": {
            "n_distinct_users_retrieval_only_v2": len(users_causal_a),
            "n_distinct_users_attribution_retrieval_v2": len(users_causal_b),
            "n_distinct_users_both_arms": len(users_causal_a & users_causal_b),
        },
        "experiment4_feasibility": {
            "note": "Users eligible for Experiment 4's primary estimate -- BOTH variants must have produced a "
                    "RESOLVED causal claim for the same user (stricter than causal_claims_user_overlap above, "
                    "which only required a causal claim to exist, resolved or not).",
            "n_users_with_resolved_causal_retrieval_only_v2": len(users_resolved_causal_a),
            "n_users_with_resolved_causal_attribution_retrieval_v2": len(users_resolved_causal_b),
            "n_eligible_users_both_arms": len(exp4_eligible_users),
            "eligible_user_ids": exp4_eligible_users,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote {out_path}")
    print(json.dumps(result, indent=2))

    if args.validation_sample_output:
        write_validation_sample(per_user_a, per_user_b, ARM_A, ARM_B, args.validation_sample_n, args.validation_sample_output)

    if args.causal_detail_output:
        causal_rows = (
            build_causal_detail_rows("retrieval_only_v2", claims_a, records_a, evidence_index, item_titles)
            + build_causal_detail_rows("attribution_retrieval_v2", claims_b, records_b, evidence_index, item_titles)
        )
        write_causal_detail_csv(causal_rows, args.causal_detail_output)

    if args.semantic_validation_sample_output:
        unresolved_rows = (
            build_semantic_validation_rows("retrieval_only_v2", claims_a, records_a, evidence_index, item_titles)
            + build_semantic_validation_rows("attribution_retrieval_v2", claims_b, records_b, evidence_index, item_titles)
        )
        write_semantic_validation_sample(unresolved_rows, args.semantic_validation_sample_output, args.semantic_validation_sample_n)


if __name__ == "__main__":
    main()
