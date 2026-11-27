# file: src/eval/semantic/build_directional_audit_sample.py
"""
Directional-correctness audit (Experiment D/"B+direction" follow-up):
independently checks whether a generated explanation correctly communicates
each historical item's TRUE signed-attribution direction (SUPPORTS/OPPOSES/
UNCLEAR, from src/explain/attribution.py's classify_signed_direction()) --
a question the semantic judge (G_prompt/UPR_pooled) never asks, and
deliberately answered WITHOUT reference to the judge's verdicts, so the two
can be cross-tabulated afterward rather than conflated.

Why this exists: after regenerating D/"B+direction" with the corrected
Rule 12 wording, G_prompt got WORSE and UPR_pooled got WORSE, not better.
Two different explanations are consistent with that number, and this audit
is how to tell them apart:
  (a) the generator is communicating attribution direction accurately, and
      doing so costs grounding/introduces more claims the judge can't
      verify (a real tradeoff between directional accuracy and groundedness);
  (b) the generator is NOT reliably communicating direction either, and the
      measured deterioration is just noise/an unrelated side effect of the
      longer, more complex rule 12 instruction -- in which case direction-
      awareness isn't costing anything FOR a real capability, because it
      isn't delivering that capability either.

Produces a BLIND review file (one row per (explanation, historical item)
pair, for every item that explanation's prompt showed). The reviewer sees
ONLY the explanation text and the item's text -- NOT its ground-truth
direction label, which lives exclusively in the separate, withheld KEY
file (comparison happens AFTER annotation, never during it). The semantic
judge's verdicts (judgement_prompt, supported/insufficient/contradicted)
are withheld there too, so the reviewer's directional-accuracy judgment
can't be anchored by either the ground truth or the judge's groundedness
judgment.

TWO separate fields per row, not one combined assessment -- collapsing
them conflates two different failures (explicit review correction, with a
real example from this exact sample: "This item was recommended because
your previous interaction with the KLAIYI hair bundles suggests an
interest in products related to hair styling..." mentions the item by
name, but never states anything about its CONTRIBUTION TO THE
RECOMMENDATION SCORE -- it only infers a user interest from the product
category. That is item_reference=mentioned, expressed_direction=not_stated,
NOT "correctly_supports" -- inferring user interest from a product is a
different claim than stating the item's attribution direction, even when
the inferred interest reads as favorable):

  item_reference:     mentioned / not_mentioned / ambiguous
      Is this specific historical item referenced in the explanation at
      all (by name or close paraphrase), regardless of whether anything is
      said about its direction? "ambiguous" = text could plausibly refer to
      this item or to a different listed item; genuinely unclear which.

  expressed_direction: supports / opposes / unclear / not_stated / ambiguous
      Only meaningful when item_reference=mentioned. Does the explanation's
      OWN language make a claim about this item's contribution to the
      recommendation -- not the user's interest, not the item's general
      desirability, but something that reads as "this interaction
      influenced the recommendation" (supports), "this interaction does
      NOT align with / worked against the recommendation" (opposes), or an
      explicit hedge (unclear)? "not_stated" = item is mentioned but the
      explanation never makes an attribution-direction claim about it at
      all (the KLAIYI case). "ambiguous" = a direction-like claim is made
      but it's genuinely unclear which way it points.

Keeping these separate is what lets "direction omission" (mentioned +
not_stated -- the generator talks about the item but never says anything
about its role in the recommendation) be reported distinctly from
"direction reversal" (mentioned + a stated direction that, once compared
against the hidden key, turns out to be the wrong one) -- two different
failure modes with different implications, collapsed by the earlier
single-field design.

Stratification: ALL (explanation, item) pairs where the item's true label
is OPPOSES or UNCLEAR are included (the cases where miscommunication is
most consequential and, per Experiment 1, not rare -- 28.7%/25.7% of
magnitude-top-3 picks were negative/near-zero), plus a random sample of
SUPPORTS-only explanations as a comparison baseline. The true-label
composition is NEVER shown during annotation -- only used afterward, by a
separate scoring step, to avoid exactly the risk of annotators resolving
ambiguous wording in the expected direction.

Report results at BOTH the item level and the explanation level once
scored (see score_directional_audit.py) -- these 518 item rows cluster
within 166 explanations; treating them as 518 independent observations
would overstate precision.

Usage:
    python -m src.eval.semantic.build_directional_audit_sample \\
        --explanations results/amazon_beauty_dev_openai_v2_top10_directional/explanations_attribution_retrieval_v2_top10_directional.json \\
                        results/amazon_beauty_dev_openai_v2_directional/explanations_attribution_retrieval_v2_directional.json \\
        --claims results/semantic_eval/claims_rule7_v2.jsonl \\
        --sample_output results/ig_audit/directional_audit_BLIND.csv \\
        --key_output results/ig_audit/directional_audit_KEY.csv \\
        --n_supports_only_sample 25 --seed 20261103
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Matches "- [SUPPORTS] <text>" / "- [OPPOSES] <text>" / "- [UNCLEAR] <text>"
# lines exactly as build_grounded_prompt_v2_directional() renders them --
# parses the real prompt text directly, the same discipline
# evidence_registry.py's parse_prompt_user_evidence() uses, rather than
# re-deriving item text from an external dataset lookup this script doesn't
# have access to.
_DIRECTIONAL_LINE_RE = re.compile(r"^- \[(SUPPORTS|OPPOSES|UNCLEAR)\]\s+(.*)$")


def parse_directional_items_from_prompt(prompt: str) -> List[Tuple[str, str]]:
    """Returns [(direction_lower, item_text), ...] in the order they appear
    in the prompt's USER EVIDENCE section."""
    items = []
    for line in prompt.split("\n"):
        m = _DIRECTIONAL_LINE_RE.match(line.strip())
        if m:
            items.append((m.group(1).lower(), m.group(2).strip()))
    return items


def load_claims_by_explanation(claims_path: str, variants: set) -> Dict[Tuple[str, str], List[Dict]]:
    by_expl: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    with open(claims_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["variant"] not in variants or not r.get("claim_text"):
                continue
            by_expl[(r["variant"], r["user_id"])].append(r)
    return by_expl


def build_rows(explanations_paths: List[str], claims_path: str) -> Tuple[List[Dict], List[Dict]]:
    variant_names = set()
    all_records = []
    for path in explanations_paths:
        records = json.load(open(path, encoding="utf-8"))
        # variant isn't stored on the explanation record itself; infer it
        # from the filename, matching generate_explanations.py's own
        # explanations_<variant>.json naming convention.
        stem = Path(path).stem
        variant = stem[len("explanations_"):] if stem.startswith("explanations_") else stem
        variant_names.add(variant)
        for r in records:
            r["_variant"] = variant
        all_records.extend(records)

    claims_by_expl = load_claims_by_explanation(claims_path, variant_names)

    sample_rows, key_rows = [], []
    for r in all_records:
        variant = r["_variant"]
        user_id = r["user_id"]
        directional_items = parse_directional_items_from_prompt(r.get("prompt", ""))
        if not directional_items:
            continue  # shouldn't happen for a directional variant's record; skip defensively

        claims = claims_by_expl.get((variant, user_id), [])
        has_non_support = any(d != "supports" for d, _ in directional_items)

        for item_idx, (direction, item_text) in enumerate(directional_items):
            row_id = f"{variant}|{user_id}|{item_idx}"
            sample_rows.append({
                "row_id": row_id, "variant": variant, "user_id": user_id,
                "target_item_id": r.get("target_item_id", ""),
                "explanation": r["explanation"],
                "item_index": item_idx, "n_items_this_explanation": len(directional_items),
                "item_text": item_text,
                # BLIND fields for the reviewer to fill in -- see module
                # docstring for exact definitions and the KLAIYI calibration
                # example. Left blank here; ground truth is NEVER in this file.
                "item_reference": "",      # mentioned / not_mentioned / ambiguous
                "expressed_direction": "",  # supports / opposes / unclear / not_stated / ambiguous (only meaningful if item_reference=mentioned)
                "reviewer_notes": "",
                "_stratum": "has_opposes_or_unclear" if has_non_support else "supports_only",
            })
            key_rows.append({
                "row_id": row_id, "true_direction": direction,
                "claims_for_this_explanation": json.dumps([
                    {"claim_text": c["claim_text"], "claim_type": c["claim_type"],
                     "judgement_prompt": c["judgement_prompt"], "cited_item_id": c.get("cited_item_id")}
                    for c in claims
                ]),
            })
    return sample_rows, key_rows


def stratified_sample(sample_rows: List[Dict], n_supports_only: int, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    non_support_rows = [r for r in sample_rows if r["_stratum"] == "has_opposes_or_unclear"]
    support_only_rows = [r for r in sample_rows if r["_stratum"] == "supports_only"]
    # stratify by EXPLANATION, not by item row, so a sampled support-only
    # explanation contributes all its item rows together (keeps each
    # explanation's full item list intact for the reviewer)
    support_only_explanations = sorted(set((r["variant"], r["user_id"]) for r in support_only_rows))
    chosen = set(rng.sample(support_only_explanations, min(n_supports_only, len(support_only_explanations))))
    sampled_support_rows = [r for r in support_only_rows if (r["variant"], r["user_id"]) in chosen]
    return non_support_rows + sampled_support_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--explanations", nargs="+", required=True)
    parser.add_argument("--claims", required=True)
    parser.add_argument("--sample_output", required=True)
    parser.add_argument("--key_output", required=True)
    parser.add_argument("--n_supports_only_sample", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()

    sample_rows, key_rows = build_rows(args.explanations, args.claims)
    key_by_id = {r["row_id"]: r for r in key_rows}

    chosen = stratified_sample(sample_rows, args.n_supports_only_sample, args.seed)
    rng = random.Random(args.seed + 1)
    rng.shuffle(chosen)  # review order doesn't correlate with stratum

    n_opposes_unclear = sum(1 for r in chosen if r["_stratum"] == "has_opposes_or_unclear")
    n_supports_only = len(chosen) - n_opposes_unclear
    print(f"{len(sample_rows)} total (explanation, item) rows across {len(args.explanations)} files.")
    print(f"Sampled {len(chosen)}: {n_opposes_unclear} from opposes/unclear-containing explanations "
          f"(ALL included), {n_supports_only} from a random sample of supports-only explanations.")

    sample_fields = ["row_id", "variant", "user_id", "target_item_id", "explanation",
                      "item_index", "n_items_this_explanation", "item_text",
                      "item_reference", "expressed_direction", "reviewer_notes"]
    with open(args.sample_output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sample_fields)
        w.writeheader()
        for r in chosen:
            w.writerow({k: r[k] for k in sample_fields})
    print(f"Wrote BLIND review file ({len(chosen)} rows) to {args.sample_output} -- "
          f"fill in TWO fields per row (ground truth is NOT in this file; see module docstring "
          f"for the full codebook and the KLAIYI calibration example):\n"
          f"  item_reference: mentioned / not_mentioned / ambiguous\n"
          f"  expressed_direction: supports / opposes / unclear / not_stated / ambiguous "
          f"(only meaningful if item_reference=mentioned; use 'not_stated' when the item is named "
          f"but the explanation never claims anything about its contribution to the recommendation "
          f"score -- e.g. inferring a user interest from the product is NOT an expressed direction)\n"
          f"Do NOT open the key file until every row above is annotated and frozen.")

    key_fields = ["row_id", "true_direction", "claims_for_this_explanation"]
    with open(args.key_output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=key_fields)
        w.writeheader()
        for r in chosen:
            w.writerow({k: key_by_id[r["row_id"]][k] for k in key_fields})
    print(f"Wrote held-out KEY file ({len(chosen)} rows) to {args.key_output} -- "
          f"do not open until the blind review above is complete.")


if __name__ == "__main__":
    main()
