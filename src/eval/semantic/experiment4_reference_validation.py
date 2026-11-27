# file: src/eval/semantic/experiment4_reference_validation.py
"""
Experiment 4 reference validation: a single, frozen, auditable pipeline
covering all 235 causal_connection claims (the 37 the automated resolver
resolved and the 198 it didn't), replacing the ad hoc split review that
preceded it. Produces a dataset Experiment 4's counterfactual comparison can
be built on, without touching SASRec, IG, the explanation generator, or
counterfactual_masking.py.

Two subcommands:

  export   -- builds two files from claims_rule7.jsonl + the real history:
      - a HUMAN-FACING file (--human_output): one row per claim, full
        claim_text, full explanation_text, target_item_title (+ a
        claim_names_target_item flag -- NOT withheld, see
        ig_reference_alignment.py's build_semantic_validation_rows for why
        target identity is ground truth, not an automated inference),
        and the user's FULL historical item listing (untruncated). Carries
        forward the prior 37-claim review's labels as read-only
        provisional_classification/provisional_notes columns, clearly
        separate from the blank columns for the new, final human_* labels.
        Deliberately excludes resolved_item_id, match_method, cited_item_id,
        influential_item_ids, b_u, and every other automated-resolver/IG/
        score signal -- those go in the audit file instead.
      - an AUDIT file (--audit_output): claim_id-keyed, carries exactly the
        signals withheld above, joined back in only AFTER validation.

  validate -- takes a completed human-facing file (plus the audit file),
      runs the explicit checks below, and -- only if they all pass --
      writes the frozen output (e.g. experiment4_validated_references_v1.csv)
      plus the revised semantic-grounding rate, item-level traceability
      rate, resolver precision, and matched-user eligibility count.
      Checks:
        1. All 235 causal claims represented exactly once.
        2. No validated historical_item_id falls outside that user's real
           history (checked against evidence_index.train_seq, not just the
           k=RAW_HISTORY_K-truncated listing shown to the reviewer).
        3. Every explicit_unique_historical_reference row has a non-blank
           historical_item_id; if that item occurs more than once in the
           user's real sequence, flagged as historical_position_ambiguous
           rather than silently picking an occurrence.
        4. Every non-item-level class (brand_level_not_unique_item,
           generic_or_category_reference, not_identifiable) has a BLANK
           historical_item_id -- inconsistent labeling is an error, not a
           silent override.
        5. The original 37-resolved/198-unresolved split remains
           reconstructable (via the audit file's was_auto_resolved field).
        6. Missing human_classification is reported as INCOMPLETE and
           excluded from the final statistics -- never treated as
           not_identifiable by default.
      incorrect_item_resolution is computed here, post hoc, as a resolver-
      error diagnostic (did the automated resolver's guess match the
      validated ground truth?) -- NOT a fifth semantic class, so reference
      quality and resolver quality stay independently measurable.

Usage:
    python -m src.eval.semantic.experiment4_reference_validation export \\
        --claims results/semantic_eval/claims_rule7.jsonl \\
        --config configs/beauty_dev.yaml \\
        --prior_review results/ig_audit/experiment4_causal_resolutions_review.csv \\
        --human_output results/ig_audit/experiment4_validation_human.csv \\
        --audit_output results/ig_audit/experiment4_validation_audit.csv

    # after human_output is filled in and renamed/saved:
    python -m src.eval.semantic.experiment4_reference_validation validate \\
        --human_labels results/ig_audit/experiment4_validation_human_LABELED.csv \\
        --audit results/ig_audit/experiment4_validation_audit.csv \\
        --config configs/beauty_dev.yaml \\
        --output results/ig_audit/experiment4_validated_references_v1.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from src.eval.semantic.ig_reference_alignment import (
    ARM_A, ARM_B, RAW_HISTORY_K,
    distinctive_tokens, load_claims_for_arm, load_item_titles, load_records,
    resolve_claim_to_item_detailed,
)

ITEM_LEVEL_CLASS = "explicit_unique_historical_reference"
NON_ITEM_LEVEL_CLASSES = {"brand_level_not_unique_item", "generic_or_category_reference", "not_identifiable"}
VALID_CLASSES = {ITEM_LEVEL_CLASS} | NON_ITEM_LEVEL_CLASSES


# ---------------------------------------------------------------------------
# Shared claim universe (both subcommands build this the same way, so the
# 235-claim set and claim_id scheme can never silently drift between export
# and validate).
# ---------------------------------------------------------------------------

def build_claim_universe(claims_path: str, arms: Optional[List[Tuple[str, str, str]]] = None) -> List[Dict]:
    """Every causal_connection claim, for every arm in `arms` (default: the
    original (ARM_A, ARM_B) pair, preserving exact prior behavior), in file
    order, with a stable claim_id (user_id|arm|index-within-user-and-arm) --
    reconstructed identically by both subcommands as long as
    claims_rule7*.jsonl itself doesn't change for that arm.
    """
    universe = []
    for arm in (arms if arms is not None else (ARM_A, ARM_B)):
        arm_name = f"{arm[1]}_{arm[2]}"
        claims_by_user = load_claims_for_arm(claims_path, arm)
        for user_id, claims in claims_by_user.items():
            causal_claims = [c for c in claims if c["claim_type"] == "causal_connection"]
            for i, c in enumerate(causal_claims):
                universe.append({
                    "claim_id": f"{user_id}|{arm_name}|{i}",
                    "user_id": user_id, "arm": arm_name,
                    "claim_text": c["claim_text"],
                    "resolved_item_id": c.get("cited_item_id"),  # placeholder, overwritten below with the real resolver result
                    "cited_item_id": c.get("cited_item_id"),
                })
    return universe


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

def load_prior_review(path: Optional[str]) -> Dict[Tuple[str, str, str], Dict]:
    """Keys on (user_id, arm, claim_text) -- verified unique in the existing
    37-row file before relying on this join (see conversation record); if a
    future prior-review file ever has a duplicate key, this logs a warning
    and keeps the LAST row for that key, rather than crashing.
    """
    if not path:
        return {}
    out: Dict[Tuple[str, str, str], Dict] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row.get("resolved_item_id"):
                continue  # only the 37 previously-resolved rows carry a prior review
            key = (row["user_id"], row["arm"], row["claim_text"])
            if key in out:
                print(f"WARNING: duplicate prior-review key {key}, keeping the later row")
            out[key] = row
    return out


def build_exports(claims_path: str, config_path: str, prior_review_path: Optional[str],
                   arms: Optional[List[Tuple[str, str, str]]] = None, dataset: str = "beauty") -> Tuple[List[Dict], List[Dict]]:
    from src.eval.semantic.evidence_registry import EvidenceIndex  # lazy, same reason as ig_reference_alignment.py

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    evidence_index = EvidenceIndex(cfg)
    item_titles = load_item_titles(cfg["dataset"]["processed_csv"])

    arms = arms if arms is not None else [ARM_A, ARM_B]
    records_by_arm = {f"{arm[1]}_{arm[2]}": load_records(arm, dataset) for arm in arms}
    claims_by_arm = {f"{arm[1]}_{arm[2]}": load_claims_for_arm(claims_path, arm) for arm in arms}

    prior_review = load_prior_review(prior_review_path)

    # Need the REAL resolver result (resolved_item_id etc.) per claim, which
    # build_claim_universe doesn't compute on its own (it only carries
    # cited_item_id straight from claims_rule7.jsonl) -- recompute via the
    # same resolve_claim_to_item_detailed() used throughout, keyed by
    # (user_id, arm) so each user's item_tokens are built once.
    human_rows, audit_rows = [], []
    cache: Dict[Tuple[str, str], Dict] = {}

    for arm_name, claims_by_user in claims_by_arm.items():
        records = records_by_arm[arm_name]
        for user_id, claims in claims_by_user.items():
            record = records.get(user_id)
            if record is None:
                continue
            target_item_id = record.get("target_item_id")
            target_item_title = item_titles.get(target_item_id, "")
            target_tokens = distinctive_tokens(target_item_title)
            influential_ids = record.get("influential_item_ids", [])

            key = (user_id, arm_name)
            if key not in cache:
                history_items = evidence_index.raw_history_texts(user_id, k=RAW_HISTORY_K)
                item_ids = [it["item_id"] for it in history_items if it.get("item_id")]
                from src.eval.semantic.ig_reference_alignment import build_user_item_tokens, uniquely_resolvable_items, compute_b_u
                item_tokens = build_user_item_tokens(item_ids, item_titles)
                resolvable_item_ids = sorted(uniquely_resolvable_items(item_tokens))
                cache[key] = {
                    "history_items": history_items, "item_tokens": item_tokens,
                    "candidate_pool_size": len(history_items),
                    "resolvable_pool_size": len(resolvable_item_ids),
                    "b_u": compute_b_u(resolvable_item_ids, influential_ids),
                    "ig_top3_in_resolvable_pool": len(set(resolvable_item_ids) & set(influential_ids)),
                }
            c = cache[key]
            history_listing_full = " | ".join(
                f"{it['item_id']}: {it.get('text', '')}" for it in c["history_items"] if it.get("item_id")
            )

            causal_claims = [cl for cl in claims if cl["claim_type"] == "causal_connection"]
            for i, cl in enumerate(causal_claims):
                claim_id = f"{user_id}|{arm_name}|{i}"
                det = resolve_claim_to_item_detailed(cl["claim_text"], c["item_tokens"])
                resolved_item_id = det["resolved_item_id"]
                was_auto_resolved = resolved_item_id is not None
                claim_words_overlap = bool(target_tokens & set(
                    __import__("re").findall(r"[a-zA-Z]+", cl["claim_text"].lower())
                ))

                prior = prior_review.get((user_id, arm_name, cl["claim_text"]), {})

                human_rows.append({
                    "claim_id": claim_id, "user_id": user_id, "arm": arm_name,
                    "claim_text": cl["claim_text"], "explanation_text": record.get("explanation", ""),
                    "target_item_id": target_item_id, "target_item_title": target_item_title,
                    "claim_names_target_item": claim_words_overlap,
                    "historical_items_full": history_listing_full,
                    "provisional_classification": prior.get("human_review_classification", ""),
                    "provisional_notes": prior.get("human_review_notes", ""),
                    "human_classification": "", "semantic_grounded": "",
                    "historical_item_id": "", "human_notes": "",
                })
                audit_rows.append({
                    "claim_id": claim_id, "user_id": user_id, "arm": arm_name,
                    "was_auto_resolved": was_auto_resolved,
                    "resolved_item_id": resolved_item_id or "",
                    "resolved_item_title": item_titles.get(resolved_item_id, "") if resolved_item_id else "",
                    "match_method": ("lexical_anchor_unique_token" if resolved_item_id is not None
                                     else ("unresolved_ambiguous_token_match" if det["ambiguous"]
                                           else "unresolved_no_candidate_token_match")),
                    "matched_token": ",".join(det["matched_tokens"]) if det["matched_tokens"] else "",
                    "cited_item_id": cl.get("cited_item_id") or "",
                    "ig_top3_item_ids": ",".join(influential_ids),
                    "ig_top3_in_resolvable_pool": c["ig_top3_in_resolvable_pool"],
                    "aligned_with_ig": (resolved_item_id in influential_ids) if resolved_item_id else "",
                    "b_u": c["b_u"] if c["b_u"] is not None else "",
                    "candidate_pool_size": c["candidate_pool_size"],
                    "resolvable_pool_size": c["resolvable_pool_size"],
                })

    return human_rows, audit_rows


def write_export(human_rows: List[Dict], audit_rows: List[Dict], human_output: str, audit_output: str) -> None:
    human_fields = ["claim_id", "user_id", "arm", "claim_text", "explanation_text",
                    "target_item_id", "target_item_title", "claim_names_target_item",
                    "historical_items_full",
                    "provisional_classification", "provisional_notes",
                    "human_classification", "semantic_grounded", "historical_item_id", "human_notes"]
    with open(human_output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=human_fields)
        w.writeheader()
        for row in human_rows:
            w.writerow(row)

    audit_fields = ["claim_id", "user_id", "arm", "was_auto_resolved", "resolved_item_id", "resolved_item_title",
                    "match_method", "matched_token", "cited_item_id", "ig_top3_item_ids",
                    "ig_top3_in_resolvable_pool", "aligned_with_ig", "b_u",
                    "candidate_pool_size", "resolvable_pool_size"]
    with open(audit_output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=audit_fields)
        w.writeheader()
        for row in audit_rows:
            w.writerow(row)

    n_prior_matched = sum(1 for r in human_rows if r["provisional_classification"])
    n_auto_resolved = sum(1 for r in audit_rows if r["was_auto_resolved"])
    print(f"Wrote {len(human_rows)} claims to {human_output} (human-facing, no resolver/IG/score signal).")
    print(f"Wrote {len(audit_rows)} claims to {audit_output} (audit file -- join on claim_id AFTER labeling).")
    print(f"{n_auto_resolved} claims were auto-resolved by the original pipeline; "
          f"{n_prior_matched} carry a provisional_classification from the prior 37-claim review "
          f"(expect these two numbers to match -- if not, the prior review file or claims_rule7.jsonl changed).")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

def load_human_labels(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_audit(path: str) -> Dict[str, Dict]:
    with open(path, encoding="utf-8") as f:
        return {row["claim_id"]: row for row in csv.DictReader(f)}


def _parse_bool(s: str) -> Optional[bool]:
    s = (s or "").strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    return None


def validate_and_merge(human_labels: List[Dict], audit: Dict[str, Dict], claims_path: str, config_path: str,
                        arms: Optional[List[Tuple[str, str, str]]] = None) -> Tuple[List[Dict], List[str], List[Dict]]:
    """Returns (merged_rows, errors, incomplete_rows). errors is non-empty
    iff any hard validation check fails -- callers must not trust/aggregate
    merged_rows when errors is non-empty.
    """
    from src.data.sequence import build_user_sequences, build_vocab, load_sequences, temporal_split

    errors: List[str] = []

    # Check 1: exact coverage of the claim universe actually exported for
    # labeling. Uses the audit file's claim_ids -- NOT a fresh
    # build_claim_universe(claims_path, arms=arms) recount -- because
    # build_exports() additionally requires a matching generation `record`
    # per (user_id, arm) (`if record is None: continue`), a filter
    # build_claim_universe() does not replicate. Recomputing from scratch
    # here silently disagreed with what export() actually produced whenever
    # any user's explanation failed/errored for a given arm, flagging
    # correctly-excluded claims as "missing" and (for users who shifted
    # position as a result) others as "unexpected". The audit file is
    # built by the same export() call as the human-facing file, so it is
    # the authoritative record of what was actually exported.
    expected_ids = set(audit.keys())
    seen_ids = [r["claim_id"] for r in human_labels]
    if len(seen_ids) != len(set(seen_ids)):
        dupes = {x for x in seen_ids if seen_ids.count(x) > 1}
        errors.append(f"Duplicate claim_id(s) in human_labels: {sorted(dupes)[:10]}")
    seen_set = set(seen_ids)
    missing = expected_ids - seen_set
    extra = seen_set - expected_ids
    if missing:
        errors.append(f"{len(missing)} claim_id(s) missing from human_labels (first 10): {sorted(missing)[:10]}")
    if extra:
        errors.append(f"{len(extra)} unexpected claim_id(s) in human_labels not in the claim universe (first 10): {sorted(extra)[:10]}")

    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    seq_len = cfg["model"]["seq_len"]
    df = load_sequences(cfg["dataset"]["processed_csv"])
    item2idx = build_vocab(df)
    user_seqs = build_user_sequences(df, item2idx, seq_len)
    train_seq, _valid_target, _test_target = temporal_split(user_seqs)

    merged_rows: List[Dict] = []
    incomplete_rows: List[Dict] = []

    for row in human_labels:
        claim_id = row["claim_id"]
        a = audit.get(claim_id)
        if a is None:
            errors.append(f"claim_id {claim_id} has no matching audit row -- cannot validate or merge")
            continue

        classification = (row.get("human_classification") or "").strip()
        historical_item_id = (row.get("historical_item_id") or "").strip()

        # Check 6: missing labels are INCOMPLETE, never silently not_identifiable.
        if not classification:
            incomplete_rows.append(row)
            continue
        if classification not in VALID_CLASSES:
            errors.append(f"claim_id {claim_id}: human_classification={classification!r} is not one of {sorted(VALID_CLASSES)}")
            continue

        # Check 3/4: item-level class requires historical_item_id; every
        # other class must have it blank.
        if classification == ITEM_LEVEL_CLASS and not historical_item_id:
            errors.append(f"claim_id {claim_id}: classification={ITEM_LEVEL_CLASS} but historical_item_id is blank")
            continue
        if classification in NON_ITEM_LEVEL_CLASSES and historical_item_id:
            errors.append(f"claim_id {claim_id}: classification={classification} but historical_item_id={historical_item_id!r} is non-blank")
            continue

        historical_position_ambiguous = None
        n_occurrences = None
        if historical_item_id:
            # Check 2: validated item must actually be in this user's real history.
            user_id = row["user_id"]
            vocab_idx = item2idx.get(historical_item_id)
            seq = train_seq.get(user_id, [])
            n_occurrences = seq.count(vocab_idx) if vocab_idx is not None else 0
            if n_occurrences == 0:
                errors.append(f"claim_id {claim_id}: historical_item_id={historical_item_id!r} does not appear in "
                              f"{user_id}'s real history -- invalid reference")
                continue
            # Check 3 (ambiguity flag, not an error): multiple occurrences -> flag, don't guess.
            historical_position_ambiguous = n_occurrences > 1

        semantic_grounded = _parse_bool(row.get("semantic_grounded"))
        if semantic_grounded is None:
            errors.append(f"claim_id {claim_id}: semantic_grounded is not a parseable true/false value: {row.get('semantic_grounded')!r}")
            continue

        resolved_item_id = a.get("resolved_item_id") or None
        was_auto_resolved = _parse_bool(a.get("was_auto_resolved")) or False
        incorrect_item_resolution = was_auto_resolved and (
            classification != ITEM_LEVEL_CLASS or historical_item_id != resolved_item_id
        )

        merged_rows.append({
            **row, **{f"audit_{k}": v for k, v in a.items() if k != "claim_id"},
            "n_occurrences_in_history": n_occurrences,
            "historical_position_ambiguous": historical_position_ambiguous,
            "incorrect_item_resolution": incorrect_item_resolution,
        })

    return merged_rows, errors, incomplete_rows


def compute_final_statistics(merged_rows: List[Dict], pair_for_eligibility: Optional[Tuple[str, str]] = None) -> Dict:
    """`pair_for_eligibility`: which two arm-name strings (as they appear in
    r["arm"], e.g. "attribution_retrieval_v2") to compute the paired
    eligible-user count for -- default None reproduces the ORIGINAL
    hardcoded pair ("retrieval_only_v2", "attribution_retrieval_v2") exactly.
    `n_semantic_grounded`/`n_item_level` are now built dynamically from
    whatever arm names actually appear in merged_rows, rather than two
    hardcoded dict keys, so this works unchanged for any number of arms --
    only the single pairwise "eligible for Experiment 4's counterfactual
    comparison" number needs a specific pair named.
    """
    from collections import defaultdict

    users = sorted({r["user_id"] for r in merged_rows})
    by_arm_user_traceable: Dict[str, set] = defaultdict(set)
    n_semantic_grounded: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [count, total]
    n_item_level: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    n_auto_resolved = 0
    n_resolver_correct = 0

    for r in merged_rows:
        arm = r["arm"]
        sg = _parse_bool(r.get("semantic_grounded"))
        n_semantic_grounded[arm][1] += 1
        if sg:
            n_semantic_grounded[arm][0] += 1

        is_item_level = r["human_classification"] == ITEM_LEVEL_CLASS
        n_item_level[arm][1] += 1
        if is_item_level:
            n_item_level[arm][0] += 1
            by_arm_user_traceable[arm].add(r["user_id"])

        was_auto_resolved = _parse_bool(r.get("audit_was_auto_resolved")) or False
        if was_auto_resolved:
            n_auto_resolved += 1
            if not r["incorrect_item_resolution"]:
                n_resolver_correct += 1

    arm_1, arm_2 = pair_for_eligibility if pair_for_eligibility is not None else ("retrieval_only_v2", "attribution_retrieval_v2")
    traceable_1 = by_arm_user_traceable.get(arm_1, set())
    traceable_2 = by_arm_user_traceable.get(arm_2, set())
    eligible = sorted(traceable_1 & traceable_2)

    return {
        "n_claims_validated": len(merged_rows),
        "semantic_grounded_rate": {
            arm: (c / t if t else None) for arm, (c, t) in n_semantic_grounded.items()
        },
        "item_level_traceability_rate": {
            arm: (c / t if t else None) for arm, (c, t) in n_item_level.items()
        },
        "resolver_precision": (n_resolver_correct / n_auto_resolved) if n_auto_resolved else None,
        "n_auto_resolved": n_auto_resolved, "n_resolver_correct": n_resolver_correct,
        "experiment4_eligible_users_v2": {
            f"n_traceable_{arm_1}": len(traceable_1),
            f"n_traceable_{arm_2}": len(traceable_2),
            "n_eligible_both_arms": len(eligible),
            "eligible_user_ids": eligible,
            "pair": [arm_1, arm_2],
        },
    }


def write_validated_output(merged_rows: List[Dict], output: str) -> None:
    if not merged_rows:
        return
    fieldnames = list(merged_rows[0].keys())
    with open(output, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in merged_rows:
            w.writerow(row)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_arms(arms_str: Optional[str]) -> Optional[List[Tuple[str, str, str]]]:
    if not arms_str:
        return None
    return [("gpt-4o-mini", v.strip(), "v2") for v in arms_str.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export")
    p_export.add_argument("--claims", required=True)
    p_export.add_argument("--config", required=True)
    p_export.add_argument("--prior_review", default=None)
    p_export.add_argument("--human_output", required=True)
    p_export.add_argument("--audit_output", required=True)
    p_export.add_argument("--arms", default=None,
                           help="comma-separated variant names (model=gpt-4o-mini, version=v2 assumed), e.g. "
                                "'attribution_retrieval_top10,attribution_retrieval_top10_directional,"
                                "attribution_retrieval_directional'. Default: the original (retrieval_only, "
                                "attribution_retrieval) pair -- unchanged behavior if omitted.")
    p_export.add_argument("--dataset", default="beauty",
                           help="which dataset's saved explanation records to pull from (see "
                                "ig_reference_alignment.py's RESULT_PATHS_SUBSET). Default 'beauty' preserves "
                                "every prior invocation unchanged; pass --dataset yelp for a Yelp export.")

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--human_labels", required=True)
    p_validate.add_argument("--audit", required=True)
    p_validate.add_argument("--claims", required=True)
    p_validate.add_argument("--config", required=True)
    p_validate.add_argument("--output", required=True)
    p_validate.add_argument("--arms", default=None, help="same meaning as export's --arms; must match whatever export used to build this claim universe")
    p_validate.add_argument("--eligibility_pair", default=None,
                             help="comma-separated pair of arm-name strings (as they appear in the arm column, "
                                  "e.g. 'retrieval_only_v2,attribution_retrieval_top10_v2') to compute the paired "
                                  "eligible-user count for. Default: the original retrieval_only_v2/"
                                  "attribution_retrieval_v2 pair.")

    args = parser.parse_args()

    if args.command == "export":
        arms = _parse_arms(args.arms)
        human_rows, audit_rows = build_exports(args.claims, args.config, args.prior_review, arms=arms, dataset=args.dataset)
        write_export(human_rows, audit_rows, args.human_output, args.audit_output)
        return

    # validate
    arms = _parse_arms(args.arms)
    human_labels = load_human_labels(args.human_labels)
    audit = load_audit(args.audit)
    merged_rows, errors, incomplete_rows = validate_and_merge(human_labels, audit, args.claims, args.config, arms=arms)

    if incomplete_rows:
        print(f"INCOMPLETE: {len(incomplete_rows)} claim(s) have no human_classification yet -- "
              f"excluded from statistics, NOT treated as not_identifiable. claim_ids: "
              f"{[r['claim_id'] for r in incomplete_rows][:10]}{'...' if len(incomplete_rows) > 10 else ''}")

    if errors:
        print(f"\nVALIDATION FAILED -- {len(errors)} error(s), nothing written:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)

    if incomplete_rows:
        print("\nValidation checks PASSED for all complete rows, but labeling is not yet finished -- "
              "not writing a frozen output while rows remain incomplete. Finish labeling and rerun.")
        raise SystemExit(1)

    write_validated_output(merged_rows, args.output)
    eligibility_pair = tuple(x.strip() for x in args.eligibility_pair.split(",")) if args.eligibility_pair else None
    stats = compute_final_statistics(merged_rows, pair_for_eligibility=eligibility_pair)
    print(f"\nAll validation checks passed. Wrote frozen output to {args.output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
