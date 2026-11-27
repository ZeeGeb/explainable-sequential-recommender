# file: src/eval/semantic/experiment4_explanation_level_classification.py
"""
Revalidates all 235 Experiment-4 causal-claim classifications using the
FULL explanation_text, not just the isolated claim_text.

Trigger: direct inspection found a claim (claim_id
AFKTN3TYXFR55ULODWZV6S2JLODA|retrieval_only_v2|0) whose claim_text --
"The recommended item was suggested because of your recent history with
SheaMoisture products." -- is brand-level in isolation, but whose
explanation_text names a specific real historical product verbatim:
"...such as the Fruit Fusion Coconut Water Weightless Creme Rinse..."
exactly matching B01AVIAV2M in the user's real history. The original
claim-level-only classifier (classify_exp4.py) never saw this, because it
only ever matched claim_text against history.

Produces TWO separate classification fields per claim (never collapsed
into one):

  claim_classification
      What the isolated claim sentence alone identifies. Same four-tier
      scheme and same Rules 1-4 as classify_exp4.py's classify(), but see
      the title-source fix below -- this field is RECOMPUTED here, not
      merely carried forward, because the fix changes its inputs too.

  explanation_reference_classification
      What the COMPLETE explanation_text uniquely identifies. Starts from
      claim_classification; is upgraded to explicit_unique_historical_reference
      only when an exact multi-word phrase match (the SAME strong-match
      Rule 2 used at claim level -- not the weaker distinctive-token-overlap
      Rules 3/4, which are too permissive to run against long multi-sentence
      text) uniquely identifies one historical item's title inside the full
      explanation_text. Brand-token-only matches never trigger an upgrade on
      their own (BRAND_TOKENS safeguard, same as claim level) -- per the
      explicit instruction that brand-match-alone must not be used to infer
      a specific product.

      This script automates conditions (1) full explanation names a
      specific product and (2) that product exists in the user's real
      history. It does NOT automate condition (3) -- that the explanation
      connects the product to the STATED REASON for the recommendation,
      as opposed to an incidental aside -- or condition (4) -- unique
      SASRec sequence position, which is experiment4_case_study.py's job.
      Every candidate this script proposes is therefore marked
      explanation_level_needs_human_confirmation=True and carries the exact
      supporting sentence, so conditions (3)+(4) get an explicit human/
      sequence check before being trusted, not silently assumed.

      Also flagged (not silently resolved): explanation_level_target_title_overlap_risk
      -- True when the matched phrase could equally describe the TARGET
      item's own title (e.g. same brand/series language), which would mean
      the explanation is re-describing the recommended item, not naming a
      historical one.

ALSO fixes a latent bug shared with classify_exp4.py: historical-item
titles for phrase-matching were being read out of historical_items_full,
which is the LONG title+meta description string -- the exact format
already shown, in ig_reference_alignment.py's load_item_titles() fix, to
produce boilerplate false positives (titles up to 4205 chars, matches on
common marketing words). This script instead loads clean, short titles
directly from the raw Amazon metadata (data/raw/amazon_beauty/meta.jsonl.gz),
the same principle as that earlier fix, applied consistently to BOTH
fields -- which is why claim_classification is recomputed here rather than
carried forward unchanged.

Usage:
    python -m src.eval.semantic.experiment4_explanation_level_classification \\
        --human_export results/ig_audit/experiment4_validation_human.csv \\
        --meta_jsonl_gz data/raw/amazon_beauty/meta.jsonl.gz \\
        --output results/ig_audit/experiment4_validation_human_REVALIDATED.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from src.eval.semantic.ig_reference_alignment import distinctive_tokens

NEGATION_PATTERNS = [
    r"isn't a direct link", r"no direct (connection|link)", r"cannot be directly linked",
    r"not directly (linked|connected)", r"no clear (connection|link)",
]

LOCAL_EXTRA_GENERIC = {"gel", "polish", "kit", "lamp", "drill", "bag", "organizer",
                        "tool", "tools", "set", "accessory", "accessories", "bits", "bit"}

NAMED_THEME_WORDS = {
    "beauty", "personal", "care", "grooming", "haircare", "skincare", "hygiene",
    "wellness", "aesthetics", "appearance", "cosmetic", "cosmetics", "makeup",
    "nail", "hair", "skin", "self-care",
}
BRAND_TOKENS = {"ahava", "biolage", "sheamoisture", "melodysusie", "tweezerman"}

CLASSES = (
    "explicit_unique_historical_reference", "brand_level_not_unique_item",
    "generic_or_category_reference", "not_identifiable",
)


def load_item_titles(meta_jsonl_gz: str) -> Dict[str, str]:
    """Clean, short titles keyed by parent_asin, read directly from the raw
    Amazon metadata -- bypasses historical_items_full's long title+meta
    description entirely. See module docstring."""
    titles: Dict[str, str] = {}
    with gzip.open(meta_jsonl_gz, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            titles[d["parent_asin"]] = d.get("title", "") or ""
    return titles


# 10-char ASIN-like token immediately followed by ": ", required to contain
# at least one digit -- without the digit requirement, all-caps marketing
# section headers that happen to be exactly 10 letters (e.g. "DIRECTIONS:",
# "COLLECTION:") were being picked up as bogus "item ids".
_ITEM_ID_PATTERN = re.compile(r"\b(?=[A-Z0-9]{10}: )(?=[A-Z0-9]*\d)([A-Z0-9]{10}): ")


def parse_history_ids(historical_items_full: str) -> List[str]:
    """Extracts item ids via their fixed-width ASIN-like prefix pattern,
    rather than splitting the whole string on ' | ' -- some items' own raw
    title+meta descriptions contain a literal ' | ' substring (seen e.g. in
    a Kenra product title), which breaks a naive split into bogus
    description-fragment "ids". Deduplicates, since the same id can appear
    more than once in historical_items_full."""
    seen = []
    for iid in _ITEM_ID_PATTERN.findall(historical_items_full):
        if iid not in seen:
            seen.append(iid)
    return seen


def words(s: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", s.lower())


def has_real_distinctive_token(phrase: str) -> bool:
    toks = distinctive_tokens(phrase)
    return bool(toks - LOCAL_EXTRA_GENERIC)


def longest_common_word_ngram(a_words: List[str], b_words: List[str]) -> Tuple[int, str]:
    best_len, best_phrase = 0, ""
    for i in range(len(a_words)):
        for j in range(len(b_words)):
            k = 0
            while i + k < len(a_words) and j + k < len(b_words) and a_words[i + k] == b_words[j + k]:
                k += 1
            if k > best_len:
                best_len, best_phrase = k, " ".join(a_words[i:i + k])
    return best_len, best_phrase


def strong_phrase_match(text_words: List[str], history: List[Tuple[str, str]],
                         require_not_names_target: bool = False) -> Optional[Dict]:
    """Rule 2 only: an exact multi-word phrase match, unique to one
    historical item's clean title. Returns None if nothing clears the bar.
    `history` is a list of (item_id, clean_title)."""
    best = (0, "", "", "")
    tied: List[Tuple[str, str]] = []
    for iid, title in history:
        n, phrase = longest_common_word_ngram(text_words, words(title))
        if n > best[0]:
            best, tied = (n, phrase, iid, title), [(iid, title)]
        elif n == best[0] and n > 0:
            tied.append((iid, title))

    if len(tied) != 1 or best[0] == 0:
        return None
    phrase_has_distinctive = has_real_distinctive_token(best[1])

    if best[0] >= 4:
        return {"n_words": best[0], "phrase": best[1], "item_id": best[2], "title": best[3]}
    if best[0] == 3 and phrase_has_distinctive:
        return {"n_words": best[0], "phrase": best[1], "item_id": best[2], "title": best[3]}
    return None


def classify_claim_level(claim_text: str, claim_names_target_item: bool,
                          history: List[Tuple[str, str]]) -> Tuple[str, object, str, str]:
    """Rules 1-4, same logic as classify_exp4.py's classify(), but matched
    against clean titles (the fix) rather than long descriptions."""
    claim_lower = claim_text.lower()
    claim_w = words(claim_text)
    claim_dist = distinctive_tokens(claim_text)

    for pat in NEGATION_PATTERNS:
        if re.search(pat, claim_lower):
            return "not_identifiable", False, "", "Claim explicitly denies a direct historical link."

    match = strong_phrase_match(claim_w, history)
    if match is not None:
        if match["n_words"] == 3 and claim_names_target_item:
            pass  # 3-word matches are rejected if the claim ALSO names the target item (Sorbus safeguard)
        else:
            return ("explicit_unique_historical_reference", True, match["item_id"],
                     f"Exact {match['n_words']}-word phrase match to a single historical item: {match['phrase']!r}.")

    matches = []
    for iid, title in history:
        overlap = claim_dist & distinctive_tokens(title)
        if overlap:
            matches.append((iid, title, overlap))

    if len(matches) >= 2:
        return ("generic_or_category_reference", True, "",
                 f"Shared distinctive word(s) {sorted(set().union(*(m[2] for m in matches)))} match multiple historical items -- not uniquely resolvable.")
    if len(matches) == 1:
        iid, title, overlap = matches[0]
        if overlap & BRAND_TOKENS:
            return ("brand_level_not_unique_item", True, "",
                     f"Claim names brand {sorted(overlap & BRAND_TOKENS)} at brand level (not a specific product), matching {title!r}.")
        return ("generic_or_category_reference", True, "",
                 f"Single coincidental distinctive-word match ({sorted(overlap)}) to {title!r}, not a brand or specific product name.")

    named = set(words(claim_text)) & NAMED_THEME_WORDS
    if named:
        return ("generic_or_category_reference", "unverified", "",
                 f"Claim names a theme/category ({sorted(named)}) with NO underlying lexical evidence against the user's real history -- semantic_grounded requires separate verification, not assumed true.")

    return "not_identifiable", False, "", "No specific interaction, brand, or named category identifiable from the claim text alone."


HEDGE_PATTERNS = [
    r"no direct evidence", r"no clear (connection|link)", r"isn't a direct link",
    r"not directly (linked|connected)", r"cannot be directly linked",
    r"no direct (connection|link|evidence)", r"does not imply a specific",
]


def contains_hedge_language(explanation_text: str) -> bool:
    """True if ANYWHERE in the full explanation (not just the matched
    sentence) there is hedging language disclaiming a direct link --
    typically about whether the cited history justifies THIS specific
    target, not necessarily about the matched historical product itself,
    but real enough to warrant closer human review of condition (3) before
    trusting the upgrade."""
    low = explanation_text.lower()
    return any(re.search(p, low) for p in HEDGE_PATTERNS)


def find_explanation_level_candidate(explanation_text: str, history: List[Tuple[str, str]],
                                      target_item_title: str) -> Optional[Dict]:
    expl_w = words(explanation_text)
    match = strong_phrase_match(expl_w, history)
    if match is None:
        return None
    # NOTE: an earlier version of this function additionally required
    # n_words>=4, reasoning that the claim-level 3-word tier (safe for short
    # isolated sentences) would be too permissive against longer explanation
    # text. Checked directly against an independent blind human relabeling
    # of a 121-claim stratified sample (experiment4_audit_sample_BLIND_LABELLED_v2.csv):
    # that restriction cost 29 false negatives (phrases like "aloe vera gel",
    # "thermal shine spray", "oneleaf styling comb", "under eye cream" are
    # genuine specific-enough matches per human judgment) against only a
    # handful of ambiguous 3-word cases -- and since every match here is
    # already routed to explanation_level_needs_human_confirmation=True
    # regardless of word count, suppressing recall at this stage has no
    # offsetting precision benefit. Reverted to the same n>=3 threshold as
    # the claim-level Rule 2, relying on within-user uniqueness (len(tied)==1)
    # and has_real_distinctive_token, not a word-count floor, for precision.

    target_n, _ = longest_common_word_ngram(words(match["phrase"]), words(target_item_title))
    overlap_risk = target_n >= match["n_words"]

    sentences = re.split(r"(?<=[.!?])\s+", explanation_text)
    phrase_lower = match["phrase"].lower()
    supporting = next((s for s in sentences if phrase_lower in s.lower()), explanation_text)

    return {
        "item_id": match["item_id"], "title": match["title"], "n_words": match["n_words"],
        "phrase": match["phrase"], "supporting_text": supporting.strip(),
        "target_title_overlap_risk": overlap_risk,
    }


def classify_all(human_rows: List[Dict], item_titles: Dict[str, str]) -> List[Dict]:
    by_group: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in human_rows:
        by_group[(r["user_id"], r["arm"])].append(r)

    missing_title_ids = set()
    out: List[Dict] = []
    for (user_id, arm), group in by_group.items():
        hist_ids = parse_history_ids(group[0]["historical_items_full"])
        history = []
        for iid in hist_ids:
            t = item_titles.get(iid)
            if not t:
                missing_title_ids.add(iid)
                continue
            history.append((iid, t))

        expl_candidate = find_explanation_level_candidate(
            group[0]["explanation_text"], history, group[0]["target_item_title"])

        for r in group:
            claim_names_target = r["claim_names_target_item"] == "True"
            cls, sg, hist_id, note = classify_claim_level(r["claim_text"], claim_names_target, history)

            expl_cls, expl_hist_id, expl_note = cls, hist_id, ""
            needs_confirmation = False
            overlap_risk = False
            supporting_text = ""
            if cls == "explicit_unique_historical_reference":
                expl_note = "Same as claim_classification (already item-level at the claim level)."
            elif expl_candidate is not None:
                expl_cls = "explicit_unique_historical_reference"
                expl_hist_id = expl_candidate["item_id"]
                supporting_text = expl_candidate["supporting_text"]
                overlap_risk = expl_candidate["target_title_overlap_risk"]
                needs_confirmation = True
                expl_note = (
                    f"CANDIDATE (pending human confirmation): full explanation contains an exact "
                    f"{expl_candidate['n_words']}-word phrase match to historical item {expl_candidate['item_id']} "
                    f"({expl_candidate['title']!r}): {expl_candidate['phrase']!r}. "
                    f"Automated checks confirm this product exists in the user's real history and is uniquely "
                    f"named; NOT automated: whether the explanation connects it to the stated recommendation "
                    f"reason (vs. an incidental aside), and unique SASRec sequence position (checked downstream "
                    f"by experiment4_case_study.py)."
                )
                if overlap_risk:
                    expl_note += (
                        " FLAGGED: the matched phrase overlaps with the target item's own title -- this may be "
                        "the explanation re-describing the RECOMMENDED item (brand/series resemblance), not "
                        "naming a historical one. Review before accepting."
                    )
            else:
                expl_note = "No stronger match found at the explanation level; same as claim_classification."

            hedge = needs_confirmation and contains_hedge_language(r["explanation_text"])
            if hedge:
                expl_note += (
                    " FLAGGED: the full explanation contains hedging language elsewhere (e.g. 'no direct "
                    "evidence'/'not directly linked') disclaiming a link between the user's history and the "
                    "TARGET recommendation -- this does not necessarily negate the cited historical product "
                    "itself, but warrants extra scrutiny of condition (3) before accepting."
                )

            out.append({
                **r,
                "claim_classification": cls,
                "claim_semantic_grounded": str(sg).lower(),
                "claim_historical_item_id": hist_id,
                "claim_classification_notes": note,
                "explanation_reference_classification": expl_cls,
                "explanation_historical_item_id": expl_hist_id,
                "explanation_level_needs_human_confirmation": str(needs_confirmation).lower(),
                "explanation_level_target_title_overlap_risk": str(overlap_risk).lower(),
                "explanation_level_hedge_language_present": str(hedge).lower(),
                "explanation_level_supporting_text": supporting_text,
                "explanation_classification_notes": expl_note,
            })

    if missing_title_ids:
        print(f"WARNING: {len(missing_title_ids)} historical item_id(s) had no title in the metadata file "
              f"and were excluded from matching: {sorted(missing_title_ids)[:10]}")

    order = {r["claim_id"]: i for i, r in enumerate(human_rows)}
    out.sort(key=lambda r: order[r["claim_id"]])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--human_export", required=True)
    parser.add_argument("--meta_jsonl_gz", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.human_export, encoding="utf-8") as f:
        human_rows = list(csv.DictReader(f))
    item_titles = load_item_titles(args.meta_jsonl_gz)
    print(f"Loaded {len(item_titles)} item titles; revalidating {len(human_rows)} claims.")

    results = classify_all(human_rows, item_titles)

    fieldnames = list(human_rows[0].keys()) + [
        "claim_classification", "claim_semantic_grounded", "claim_historical_item_id", "claim_classification_notes",
        "explanation_reference_classification", "explanation_historical_item_id",
        "explanation_level_needs_human_confirmation", "explanation_level_target_title_overlap_risk",
        "explanation_level_hedge_language_present",
        "explanation_level_supporting_text", "explanation_classification_notes",
    ]
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    claim_counts = Counter(r["claim_classification"] for r in results)
    expl_counts = Counter(r["explanation_reference_classification"] for r in results)
    n_upgraded = sum(1 for r in results if r["explanation_level_needs_human_confirmation"] == "true")
    n_overlap_risk = sum(1 for r in results if r["explanation_level_target_title_overlap_risk"] == "true")
    n_hedge = sum(1 for r in results if r["explanation_level_hedge_language_present"] == "true")

    print(f"\nclaim_classification counts:       {dict(claim_counts)}")
    print(f"explanation_reference_classification counts: {dict(expl_counts)}")
    print(f"\n{n_upgraded} claim(s) upgraded at the explanation level pending human confirmation "
          f"({n_overlap_risk} flagged with target-title overlap risk, {n_hedge} flagged with hedge language "
          f"elsewhere in the explanation).")
    print(f"\nWrote {len(results)} rows to {args.output}")

    print("\nAll explanation-level upgrade candidates (need human confirmation):")
    for r in results:
        if r["explanation_level_needs_human_confirmation"] == "true":
            print(f"  claim_id={r['claim_id']}")
            print(f"    claim_text: {r['claim_text']}")
            print(f"    matched historical item: {r['explanation_historical_item_id']}")
            print(f"    supporting text: {r['explanation_level_supporting_text']}")
            print(f"    target_title_overlap_risk: {r['explanation_level_target_title_overlap_risk']}")


if __name__ == "__main__":
    main()
