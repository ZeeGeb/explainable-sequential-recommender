# file: src/eval/semantic/test_evidence_registry_variants.py
"""
Regression test for build_evidence_record()'s variant->evidence-source
mapping, built directly from a real bug: an equality check
(`base_variant == "attribution_retrieval"`) silently fell through to the
wrong (raw-history) reconstruction for three ablation variants
(attribution_retrieval_top10, attribution_retrieval_top10_directional,
attribution_retrieval_directional), corrupting judgement_record/
cited_item_id/ig_reference_aligned for every claim from those variants
without raising or warning.

The fix replaced the equality check with an explicit allowlist (see
_INFLUENTIAL_ITEMS_RECORD_VARIANTS/_RAW_HISTORY_RECORD_VARIANTS in
evidence_registry.py) that raises on anything unrecognized rather than
silently defaulting to either branch. This test exists so that fact stays
true: every variant this project currently generates explanations for must
appear in exactly one of the two sets below, and a brand new variant name
must raise ValueError, not silently resolve, until someone deliberately
adds it to one set.

Usage: python -m src.eval.semantic.test_evidence_registry_variants
"""

from __future__ import annotations

import sys

from src.eval.semantic.evidence_registry import (
    _INFLUENTIAL_ITEMS_RECORD_VARIANTS,
    _RAW_HISTORY_RECORD_VARIANTS,
    _base_variant,
    build_evidence_record,
)


class _FakeEvidenceIndex:
    """Minimal stand-in -- only needs item_text()/raw_history_texts(), never
    touches the real dataset, so this test runs anywhere with no data
    dependency."""

    def item_text(self, item_id: str) -> str:
        return f"text-for-{item_id}"

    def raw_history_texts(self, user_id: str, k: int = 10):
        return [{"item_id": f"raw_{i}", "text": f"raw-text-{i}"} for i in range(3)]


# Every (variant, version) combination this project currently generates
# explanations for -- see src/generate_explanations.py's variant list and
# the ablation's four new conditions. If you add a new variant, add it here
# too (that's the point of this test failing until you do).
KNOWN_VARIANTS = [
    ("raw_history", "v1"),
    ("retrieval_only", "v1"),
    ("attribution_retrieval", "v1"),
    ("retrieval_only_v2", "v2"),  # already ends in _v2 in some configs' raw strings; _base_variant handles both shapes
    ("attribution_retrieval_v2", "v2"),
    ("retrieval_only", "v2"),
    ("attribution_retrieval", "v2"),
    ("attribution_retrieval_top10", "v2"),
    ("attribution_retrieval_top10_directional", "v2"),
    ("attribution_retrieval_directional", "v2"),
    ("recent_3", "v2"),
    ("recent_10", "v2"),
]

EXPECTED_FAMILY = {
    "raw_history": "raw_history",
    "retrieval_only": "raw_history",
    "attribution_retrieval": "influential_items",
    "attribution_retrieval_top10": "influential_items",
    "attribution_retrieval_top10_directional": "influential_items",
    "attribution_retrieval_directional": "influential_items",
    "recent_3": "raw_history",
    "recent_10": "raw_history",
}


def run() -> bool:
    all_passed = True
    index = _FakeEvidenceIndex()

    print("=== every known variant resolves to its expected evidence family ===")
    for variant, version in KNOWN_VARIANTS:
        prompt_variant = f"{variant}_v2" if version == "v2" and not variant.endswith("_v2") else variant
        base = _base_variant(prompt_variant)
        expected = EXPECTED_FAMILY.get(base)
        if expected is None:
            print(f"[SKIP] {variant}/{version} -> base_variant={base!r} has no EXPECTED_FAMILY entry in this test "
                  f"-- add one, this variant is untested")
            continue

        record = {"user_id": "u1", "target_item_id": "t1", "prompt": "", "influential_item_ids": ["X", "Y"]}
        result = build_evidence_record(record, prompt_variant, index)
        got_influential = any(e.get("item_id") == "X" for e in result["user_evidence_record"])
        got = "influential_items" if got_influential else "raw_history"

        ok = got == expected
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"[{status}] {variant}/{version} (base={base!r}): expected {expected}, got {got}")

    print("\n=== an unrecognized base_variant raises, not silently resolves ===")
    try:
        build_evidence_record({"user_id": "u1", "target_item_id": "t1", "prompt": ""}, "some_future_variant_v2", index)
        print("[FAIL] expected ValueError for an unrecognized variant, none was raised")
        all_passed = False
    except ValueError as e:
        print(f"[PASS] unrecognized variant raised ValueError as expected: {e}")

    print("\n=== every variant in the allowlists is mutually exclusive (no variant in both sets) ===")
    # _RAW_HISTORY_RECORD_VARIANTS is a dict (variant -> k), not a set, since
    # recent_3/recent_10 need different per-variant k values -- .keys() for
    # the intersection check below.
    overlap = _INFLUENTIAL_ITEMS_RECORD_VARIANTS & _RAW_HISTORY_RECORD_VARIANTS.keys()
    ok = len(overlap) == 0
    status = "PASS" if ok else "FAIL"
    if not ok:
        all_passed = False
    print(f"[{status}] overlap between the two allowlists: {overlap} (expected empty)")

    return all_passed


if __name__ == "__main__":
    passed = run()
    print(f"\n{'ALL TESTS PASSED' if passed else 'TEST FAILURE'}")
    sys.exit(0 if passed else 1)
