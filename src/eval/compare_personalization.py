# file: src/eval/compare_personalization.py
"""
Paired v1-vs-v2 comparison for the unsupported-user-preference-rate
diagnostic (src/eval/personalization.py) -- built for the single question
the v2 prompt (src/explain/prompts.py:build_grounded_prompt_v2) exists to
answer: does separating USER EVIDENCE from TARGET EVIDENCE reduce how often
the generator infers a user preference that isn't supported by that user's
own influential history?

Deliberately recomputes personalization_support() post-hoc from each file's
saved explanation + influential_item_ids, rather than trusting any
inline-computed field in the v1/v2 JSON -- v1 was generated before this
metric existed (its JSON has no such field at all), and scoring both sides
with the exact same code path at comparison time rules out any inconsistency
from the metric having changed between the two runs. Does not regenerate
any explanations.

EVIDENCE TEXT SOURCE -- this matters more than it looks like it should.
First version of this script scored both sides against a titles-only lookup
(bare item_title, no metadata), which gave v1=25.3% and v2 in isolation did
not match its own run-time inline number at all (0.253 vs 0.06 reported by
generate_explanations.py's own summary for v2). Root cause: v2's prompt
shows the generator item_title + item_meta (src/generate_explanations.py's
item_text_lookup()), not just the title, and scoring against less text than
the generator actually saw/than the item actually has systematically
undercounts support. v1's prompt never shows influential-item text at all
(only bare IDs, that's the whole point of the comparison), so there's no
"what v1 saw" text to recover for it -- this script instead recovers the
canonical item_id -> "title. metadata" text by parsing it out of v2's own
saved prompts (the USER EVIDENCE block is rendered from the same
deterministic item_text_lookup() regardless of which variant is running, so
it's valid to reuse for scoring v1's explanations too) and scores BOTH v1
and v2 against that SAME text. This is what makes the comparison fair: any
remaining inflation from the presence-check's known permissiveness toward
long text (documented in personalization.py) applies equally to both sides,
rather than asymmetrically to whichever side's evidence recovery happened to
have less text available.

Reports THREE numbers side by side, not just the unsupported rate, because
a generator that stops making personalization claims entirely would trivially
drive the unsupported rate toward 0 while becoming useless -- the counter-
check this guards against (raised directly against this v1/v2 comparison):
  1. personalization_claim_rate: how many explanations made a personalization
     claim at all (should NOT collapse in v2 relative to v1).
  2. unsupported_user_preference_rate: of those that did, what fraction were
     unsupported by the user's own history (the rate v2 is meant to lower).
  3. McNemar's test (src/eval/stats.py:mcnemar_test) on the paired binary
     "was this user's explanation's personalization claim unsupported"
     outcome -- the discordant-pair breakdown (how many v1-unsupported cases
     became v2-supported, vs. the reverse) is more informative than the
     marginal rate change alone.

Usage:
    python -m src.eval.compare_personalization \\
        --v1 results/amazon_beauty_dev_openai/explanations_attribution_retrieval.json \\
        --v2 results/amazon_beauty_dev_openai_v2/explanations_attribution_retrieval_v2.json \\
        --titles results/amazon_beauty_dev_openai/item_titles.json
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Dict, List

from src.eval.personalization import personalization_support
from src.eval.stats import mcnemar_test, bootstrap_ci, wilcoxon_test

_USER_EVIDENCE_BLOCK_RE = re.compile(r"USER EVIDENCE.*?:\n(.*?)\n\nRECOMMENDED ITEM", re.DOTALL)


def _recover_item_text_from_v2_prompts(v2_records: List[Dict]) -> Dict[str, str]:
    """Parses the full 'title. metadata' text for each influential item straight
    out of v2's saved prompts (the only file whose prompt renders it in full --
    see module docstring). Returns item_id -> text for every influential item
    seen across the v2 file; used to score v1's explanations with the same
    text richness, not just v2's.
    """
    item_text: Dict[str, str] = {}
    for r in v2_records:
        m = _USER_EVIDENCE_BLOCK_RE.search(r.get("prompt", ""))
        if not m:
            continue
        bullets = [b[2:].strip() for b in m.group(1).split("\n") if b.startswith("- ")]
        for item_id, text in zip(r.get("influential_item_ids", []), bullets):
            item_text.setdefault(item_id, text)
    return item_text


def _score(records: List[Dict], titles: Dict[str, str]) -> Dict[str, Dict]:
    out = {}
    for r in records:
        user_evidence = [titles.get(i, "") for i in r.get("influential_item_ids", [])]
        out[r["user_id"]] = personalization_support(r["explanation"], user_evidence)
    return out


def compare(v1_path: str, v2_path: str, titles_path: str) -> Dict:
    v1_records = json.load(open(v1_path))
    v2_records = json.load(open(v2_path))
    titles_fallback = json.load(open(titles_path))

    # full "title. metadata" text recovered from v2's own prompts, falling
    # back to the bare-title lookup only for any item not covered (e.g. if
    # v2 wasn't run on the full user set) -- see module docstring for why
    # this matters more than a convenience shortcut
    titles = {**titles_fallback, **_recover_item_text_from_v2_prompts(v2_records)}

    v1_scores = _score(v1_records, titles)
    v2_scores = _score(v2_records, titles)
    common_users = sorted(set(v1_scores) & set(v2_scores))
    if not common_users:
        raise ValueError("No users in common between v1 and v2 files")

    def claim_rate(scores):
        return sum(1 for u in common_users if scores[u]["has_personalization_claim"]) / len(common_users)

    def unsupported_rate(scores):
        rated = [scores[u]["unsupported_user_preference_rate"] for u in common_users if scores[u]["has_personalization_claim"]]
        return {
            "mean": sum(rated) / len(rated) if rated else None,
            "n_with_claim": len(rated),
            "bootstrap_ci": bootstrap_ci(rated) if rated else None,
        }

    # binary "mostly unsupported" (rate > 0.5) per user, among users where
    # BOTH v1 and v2 made a personalization claim -- McNemar needs the same
    # pair of conditions evaluated on each unit, so users where only one
    # side made a claim can't enter this specific test (reported separately)
    paired_users = [u for u in common_users if v1_scores[u]["has_personalization_claim"] and v2_scores[u]["has_personalization_claim"]]
    v1_binary = [v1_scores[u]["unsupported_user_preference_rate"] > 0.5 for u in paired_users]
    v2_binary = [v2_scores[u]["unsupported_user_preference_rate"] > 0.5 for u in paired_users]

    result = {
        "n_common_users": len(common_users),
        "personalization_claim_rate": {"v1": claim_rate(v1_scores), "v2": claim_rate(v2_scores)},
        "unsupported_user_preference_rate": {"v1": unsupported_rate(v1_scores), "v2": unsupported_rate(v2_scores)},
        "mcnemar_mostly_unsupported": {
            "n_paired_users_with_claim_in_both": len(paired_users),
            "note": "table fields: true=mostly-unsupported (rate>0.5). false_to_true (v1) = v2 regressed; true_to_false (v1) = v2 improved.",
            **({"result": mcnemar_test(v1_binary, v2_binary)} if paired_users else {"result": None}),
        },
    }

    # continuous paired comparison on users with a claim in both (Wilcoxon + CI,
    # same framework as compare_variants.py, for users where the rate itself is defined on both sides)
    if paired_users:
        v1_rates = [v1_scores[u]["unsupported_user_preference_rate"] for u in paired_users]
        v2_rates = [v2_scores[u]["unsupported_user_preference_rate"] for u in paired_users]
        diffs = [b - a for a, b in zip(v1_rates, v2_rates)]
        result["paired_rate_difference_v2_minus_v1"] = {
            "wilcoxon": wilcoxon_test(v1_rates, v2_rates),
            "bootstrap_ci": bootstrap_ci(diffs),
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v1", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--titles", required=True)
    args = parser.parse_args()
    result = compare(args.v1, args.v2, args.titles)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
