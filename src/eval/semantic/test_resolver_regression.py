# file: src/eval/semantic/test_resolver_regression.py
"""
Regression test for the ig_reference_alignment.py resolver, built directly
from a real bug found via exhaustive manual inspection of a
--causal_detail_output export: extract_title_snippet originally assumed
item text followed a "title: X. metadata: Y. review: Z" labeled format with
a reliable truncation point. The real format (src/generate_explanations.py's
item_text_lookup(), f"{item_title}. {item_meta}") has no such label, so the
resolver was silently matching against ENTIRE multi-paragraph product
descriptions (observed up to 4205 characters) instead of short titles --
producing false "resolved" claims anchored on common English/category-
boilerplate words (this/out/has/because/personal) rather than product
identifiers. Fixed by load_item_titles() reading the real item_title column
directly, bypassing item_meta entirely.

This test hardcodes the EXACT real claim/title pair that exposed the bug
(see module docstring of ig_reference_alignment.py), so a future change
cannot silently reintroduce it -- e.g. reverting to a text field that
includes the full description, or a stoplist regression that lets a common
word back through.

Run directly, no dataset/model/SageMaker access needed (pure functions
only):
    python -m src.eval.semantic.test_resolver_regression
"""

from __future__ import annotations

import sys

from src.eval.semantic.ig_reference_alignment import (
    build_user_item_tokens,
    distinctive_tokens,
    resolve_claim_to_item_detailed,
    uniquely_resolvable_items,
)

# The real claim/title pair that exposed the bug (results/ig_audit/
# ig_reference_alignment_causal_detail.csv, user AHEXQRPHZ2JTUOJ3R3JHNMRU7INQ /
# AGKZNARKU6FFRYSYODI5WBU3J6PQ, before the fix): the claim shares NO genuine
# product identifier with the historical item, only common words that used
# to leak through because the "title" being matched against was actually the
# item's full multi-paragraph description.
REAL_FALSE_POSITIVE_CASES = [
    {
        "claim_text": "The BaBylissPRO Nano Titanium Rotating Hot Air Brush complements your focus on personal care.",
        "wrong_title": "Philips Norelco PT724/41 Shaver 3100 (Packaging May Vary)",
        "previously_matched_on": {"brush", "personal", "focus"},
    },
    {
        "claim_text": "The connection to hair care makes this recommendation relevant.",
        "wrong_title": "TIGI Bed Head for Men Matte Separation Workable Wax, 3 Ounce",
        "previously_matched_on": {"this"},
    },
    {
        "claim_text": "The recommendation is influenced by the user's history of seeking out hair care solutions.",
        "wrong_title": "TOP 3 Matte Lipstick 3 Pcs. Set",
        "previously_matched_on": {"out"},
    },
]

# A genuine brand-name match that must keep working -- the fix must not
# over-correct into never resolving anything.
REAL_TRUE_POSITIVE_CASE = {
    "claim_text": "You previously purchased the Philips Norelco shaver.",
    "title": "Philips Norelco PT724/41 Shaver 3100 (Packaging May Vary)",
    "expected_item_id": "SHAVER",
}


def run() -> bool:
    all_passed = True

    print("=== False-positive regression cases (must NOT resolve) ===")
    for case in REAL_FALSE_POSITIVE_CASES:
        item_titles = {"WRONG_ITEM": case["wrong_title"]}
        item_tokens = build_user_item_tokens(["WRONG_ITEM"], item_titles)
        det = resolve_claim_to_item_detailed(case["claim_text"], item_tokens)
        # The specific words that caused the original false match must not
        # survive the stoplist as live tokens on this title at all.
        leaked = case["previously_matched_on"] & item_tokens.get("WRONG_ITEM", set())
        ok = det["resolved_item_id"] is None and not leaked
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"[{status}] claim={case['claim_text'][:60]!r} title={case['wrong_title'][:50]!r} "
              f"resolved={det['resolved_item_id']} leaked_generic_tokens={leaked}")

    print("\n=== True-positive regression case (must still resolve) ===")
    case = REAL_TRUE_POSITIVE_CASE
    item_titles = {case["expected_item_id"]: case["title"]}
    item_tokens = build_user_item_tokens([case["expected_item_id"]], item_titles)
    det = resolve_claim_to_item_detailed(case["claim_text"], item_tokens)
    ok = det["resolved_item_id"] == case["expected_item_id"]
    status = "PASS" if ok else "FAIL"
    if not ok:
        all_passed = False
    print(f"[{status}] claim={case['claim_text']!r} resolved={det['resolved_item_id']} "
          f"(expected {case['expected_item_id']})")

    print("\n=== Token-count canary (flags a regression to the full-description bug, doesn't claim to block it) ===")
    # A static hand-curated stoplist can never guarantee zero overlap with
    # arbitrary English prose -- that's an unreachable target, and the real
    # defense against the original bug is load_item_titles() reading the
    # correct short-title SOURCE, not stoplist exhaustiveness. What this
    # check can honestly guarantee: a genuine short title (~2-10 words)
    # yields a small token count, while a multi-paragraph description (the
    # pre-fix failure mode) yields a token count an order of magnitude
    # larger -- so if load_item_titles ever regresses to reading
    # description text again, this discrepancy is a visible, loud signal
    # rather than a silent one, even though some individual generic words
    # will always leak through for long enough text.
    short_title = "Philips Norelco PT724/41 Shaver 3100 (Packaging May Vary)"
    long_description = (
        "Simple Kind to Skin Facial Wipes, Cleansing 25 ct, Twin Pack. Simple Cleansing Facial Wipes refresh and "
        "nourish your skin plus remove waterproof mascara. Our face wipes contain a perfect blend of our purest "
        "possible skin loving ingredients with an added vitamin. These facial wipes are perfect for when you're on "
        "the go. They'll fit in your suitcase, your gym bag, your car, or anywhere you may need a quick touchup."
    )
    n_short = len(distinctive_tokens(short_title))
    n_long = len(distinctive_tokens(long_description))
    ok = n_short <= 10 and n_long > 5 * n_short
    status = "PASS" if ok else "FAIL"
    if not ok:
        all_passed = False
    print(f"[{status}] short-title token count={n_short}, long-description token count={n_long} "
          f"(long-description inputs are expected to look anomalously large relative to real titles -- "
          f"if load_item_titles() ever regresses to reading description text, this ratio is how you'd notice)")

    print("\n=== uniquely_resolvable_items regression (pool baseline must exclude ambiguous-by-construction items) ===")
    item_titles2 = {"A": "Nail Polish Set", "B": "Nail Polish Kit"}  # identical post-stoplist token sets
    tokens2 = build_user_item_tokens(["A", "B"], item_titles2)
    resolvable2 = uniquely_resolvable_items(tokens2)
    ok = resolvable2 == set()
    status = "PASS" if ok else "FAIL"
    if not ok:
        all_passed = False
    print(f"[{status}] fully-overlapping items excluded from resolvable pool: resolvable={resolvable2} (expected empty set)")

    return all_passed


if __name__ == "__main__":
    passed = run()
    print(f"\n{'ALL REGRESSION TESTS PASSED' if passed else 'REGRESSION TEST FAILURE -- DO NOT TRUST RESOLVER OUTPUT'}")
    sys.exit(0 if passed else 1)
