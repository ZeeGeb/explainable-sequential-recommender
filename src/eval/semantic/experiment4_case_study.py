# file: src/eval/semantic/experiment4_case_study.py
"""
Experiment 4, steps 1 + 4: sequence-level validation and counterfactual case
study for the claims classified explicit_unique_historical_reference --
deliberately NOT the full 235-claim validate pipeline (that still needs all
235 labels finalized first), scoped only to the small number of claims that
pass the strictest tier, per the explicit instruction to confirm these
BEFORE spending more review time on the other 232.

For each such claim:
  1. Sequence-level validation: does historical_item_id actually occur in
     this user's real SASRec input sequence (train_seq, not just the
     k=RAW_HISTORY_K-truncated listing shown during labeling)? If it occurs
     more than once, that is reported as a positional ambiguity -- not
     silently resolved -- with the tie-break (most recent occurrence) used
     for the counterfactual step ONLY once the ambiguity is explicitly
     logged. If it does not occur at all, that claim is EXCLUDED from the
     counterfactual step and reported as a validation failure, not masked
     anyway.
  2. Counterfactual case study (only for claims that pass validation #1):
     masks/deletes the identified position and reports the ORIGINAL score,
     the deletion-intervention score, the masking-intervention score, and
     both signed and absolute deltas for each -- per-case, descriptive
     only. With only a handful of cases, no bootstrap CI or population-level
     comparison is computed or implied; this illustrates whether the
     identified interaction has ANY measurable behavioural effect, not
     whether one explanation arm is more faithful than the other.

Reuses deletion_score/masked_score/score from counterfactual_masking.py and
load_model from ig_attribution_audit.py directly -- no new intervention
logic, no changes to either frozen script.

Usage:
    python -m src.eval.semantic.experiment4_case_study \\
        --validation_csv results/ig_audit/experiment4_validation_human_PROPOSED.csv \\
        --config configs/beauty_dev.yaml \\
        --output results/ig_audit/experiment4_case_study.json \\
        --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import Dict, List, Optional

import yaml

from src.data.sequence import build_user_sequences, build_vocab, load_sequences, pad_sequence, temporal_split
from src.eval.counterfactual_masking import deletion_score, masked_score, score
from src.eval.ig_attribution_audit import load_model

ITEM_LEVEL_CLASS = "explicit_unique_historical_reference"


def load_item_level_claims(validation_csv: str) -> List[Dict]:
    with open(validation_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    claims = [r for r in rows if r.get("human_classification") == ITEM_LEVEL_CLASS]
    missing_item_id = [r["claim_id"] for r in claims if not r.get("historical_item_id")]
    if missing_item_id:
        raise SystemExit(f"{len(missing_item_id)} claim(s) classified {ITEM_LEVEL_CLASS} but missing "
                          f"historical_item_id -- fix before running: {missing_item_id}")
    return claims


def run_case(claim: Dict, model, item2idx: Dict[str, int], train_seq: Dict[str, List[int]],
             test_target: Dict[str, int], seq_len: int, device: str) -> Dict:
    user_id = claim["user_id"]
    historical_item_id = claim["historical_item_id"]

    result: Dict = {
        "claim_id": claim["claim_id"], "user_id": user_id, "arm": claim["arm"],
        "claim_text": claim["claim_text"], "historical_item_id": historical_item_id,
    }

    full_hist = train_seq.get(user_id)
    if full_hist is None:
        result["validation_status"] = "ERROR: user_id not found in reconstructed sequences"
        return result
    full_hist = full_hist[-seq_len:]

    vocab_idx = item2idx.get(historical_item_id)
    if vocab_idx is None:
        result["validation_status"] = "FAIL: historical_item_id not found in the item vocabulary at all"
        return result

    occurrences = [i for i, v in enumerate(full_hist) if v == vocab_idx]
    result["n_occurrences_in_history"] = len(occurrences)
    if not occurrences:
        result["validation_status"] = (
            f"FAIL: historical_item_id does not occur in {user_id}'s real train_seq "
            f"(n_real_items={len(full_hist)}) -- EXCLUDED from the counterfactual step."
        )
        return result

    ambiguous = len(occurrences) > 1
    result["historical_position_ambiguous"] = ambiguous
    # Tie-break (most recent occurrence), applied ONLY after logging the
    # ambiguity explicitly -- never silently.
    chosen_real_index = occurrences[-1]
    result["chosen_real_index"] = chosen_real_index
    if ambiguous:
        result["validation_status"] = (
            f"PASS WITH AMBIGUITY: occurs {len(occurrences)} times at real-sequence indices {occurrences}; "
            f"using the most recent occurrence (index {chosen_real_index}) per the standing tie-break rule."
        )
    else:
        result["validation_status"] = f"PASS: occurs exactly once, at real-sequence index {chosen_real_index}."

    target_idx = test_target.get(user_id)
    if target_idx is None:
        result["validation_status"] += " ERROR: no test_target found for this user, cannot score."
        return result

    seq_ids = pad_sequence(full_hist, seq_len)
    offset = seq_len - len(full_hist)
    padded_position = offset + chosen_real_index

    original = score(model, seq_ids, target_idx, device)
    del_s = deletion_score(model, full_hist, [padded_position], seq_len, target_idx, device)
    mask_s = masked_score(model, seq_ids, [padded_position], target_idx, device)

    result.update({
        "original_score": original,
        "deletion_score": del_s, "deletion_signed_delta": original - del_s, "deletion_abs_delta": abs(original - del_s),
        "masking_score": mask_s, "masking_signed_delta": original - mask_s, "masking_abs_delta": abs(original - mask_s),
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation_csv", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    claims = load_item_level_claims(args.validation_csv)
    print(f"Found {len(claims)} claim(s) classified {ITEM_LEVEL_CLASS} in {args.validation_csv}")
    if not claims:
        print("Nothing to validate or score. Exiting.")
        return

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["model"]["seq_len"]

    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, test_target = temporal_split(user_seqs)

    model = load_model(cfg["paths"]["checkpoint_dir"], args.device)

    results = [run_case(c, model, item2idx, train_seq, test_target, seq_len, args.device) for c in claims]

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nWrote {len(results)} case(s) to {args.output}\n")
    for r in results:
        print("=" * 70)
        print(f"claim_id: {r['claim_id']}  (user {r['user_id']}, arm {r['arm']})")
        print(f"claim_text: {r['claim_text']}")
        print(f"validation: {r['validation_status']}")
        if "original_score" in r:
            print(f"  original_score={r['original_score']:.4f}")
            print(f"  deletion:  score={r['deletion_score']:.4f}  signed_delta={r['deletion_signed_delta']:+.4f}  abs_delta={r['deletion_abs_delta']:.4f}")
            print(f"  masking:   score={r['masking_score']:.4f}  signed_delta={r['masking_signed_delta']:+.4f}  abs_delta={r['masking_abs_delta']:.4f}")

    n_pass = sum(1 for r in results if r["validation_status"].startswith(("PASS", )))
    n_fail = len(results) - n_pass
    print(f"\n{n_pass}/{len(results)} passed sequence validation, {n_fail} failed. "
          "Reminder: with this few cases, these are illustrative, per-case observations -- "
          "not a population-level faithfulness comparison between explanation variants.")


if __name__ == "__main__":
    main()
