# file: src/eval/semantic/run_claim_evaluation.py
"""
Driver for Experiment 4 (semantic claim verification) across all (model,
variant, version) result sets. For each saved explanation: builds its
provenance-tagged evidence (evidence_registry.py), extracts atomic claims
(claim_extraction.py), and judges each claim TWICE -- once against the
user's true underlying records (judgement_record) and once against only
what that explanation's saved prompt actually showed (judgement_prompt) --
via entailment_judge.py. Writes one JSONL record per claim.

The second (prompt) judgement is SKIPPED, not duplicated, when the prompt
evidence is equivalent to the record evidence -- same (item_id, text) pairs,
not merely the same multiset of non-empty text (see _evidence_equivalent
below; a text-only comparison was flagged on review as unsafe, since it
could call two views "the same" even when one carries extra bare-ID-only
entries the other lacks, silently losing the narrow history-membership
claims those bare IDs can support) -- common for raw_history and v2's
attribution_retrieval_v2/retrieval_only_v2, where what was shown IS the true
history/influential items. A real second call happens wherever the two
views' composition genuinely differs (mainly v1's retrieval_only/
attribution_retrieval, where the prompt's user evidence is bare IDs with no
text while the record evidence has full text for the same items).

Needs OPENAI_API_KEY set in this shell (never hardcoded) -- this is why this
runs on SageMaker rather than locally, same security rule as every other
OpenAI-dependent script in this project. Needs NO SASRec/GPU inference of
its own, only the already-saved explanation files and the processed CSV
(for evidence_registry.py's ground-truth history/item-text reconstruction).

FAILURE HANDLING: every explanation gets a record written, success or not.
A failure (extraction error, judge error) writes a status line with
status != "ok" and a failure_reason, rather than being silently dropped --
dropping it would corrupt every downstream denominator without anyone
noticing. Explanations with zero extractable claims also get an explicit
status="ok_no_claims" line, distinct from a failure.

Resumable and concurrent: already-processed explanations (identified by
model/variant/version/user_id) are skipped on restart by reading the
existing output file first; explanation-level work runs in a thread pool
(I/O-bound), with a lock around the shared output file.

A run-manifest (judge/extraction model name, prompt text hashes, code
version via git-independent content hash, timestamp) is written alongside
the claims file, so the evaluation configuration used for a given results
file is recorded rather than implicit -- "freeze the configuration" from
the review means being able to prove what configuration produced a given
output file later, not just remembering not to change the code mid-run.

Usage:
    # pilot first -- 2-3 explanations per group is a connectivity/parsing
    # smoke test, NOT a real pilot; use --limit 3 (randomly sampled per
    # group, see PILOT_SAMPLE_SEED) plus --user_ids naming a handful of
    # curated cases known to cover difficult patterns (verbatim copying,
    # prompt/instruction-format leakage, low-lexical-overlap paraphrases,
    # fabricated preferences, zero-claim outputs). Verify any such ids
    # actually exist in each RESULT_PATHS file before relying on them (e.g.
    # `grep -l <id> results/*/explanations_*.json`).
    python -m src.eval.semantic.run_claim_evaluation \\
        --config configs/beauty_dev.yaml \\
        --output results/semantic_eval/claims_pilot.jsonl \\
        --limit 3 \\
        --user_ids AHKBLYGXO5OUDNHSEBVQWRMAIXFQ,AENGEFHFAPFLM6RWTRKUAIBBXHUA,AFKCQWD7QOJE5ZNWIWVBJPYVT42Q,AE6EYG67GVYIYB4IM5CYAZCRYAHA,AESEQLEGLQADAUXLD2XAWXYDK3AQ,AFEYKWXCTKM2C44VTY45IPMS36AA \\
        --workers 4

    # full run, after pilot inspection
    python -m src.eval.semantic.run_claim_evaluation \\
        --config configs/beauty_dev.yaml \\
        --output results/semantic_eval/claims.jsonl \\
        --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.eval.semantic.evidence_registry import EvidenceIndex, build_evidence_record, _base_variant
from src.eval.semantic.claim_extraction import extract_claims, EXTRACTION_PROMPT
from src.eval.semantic.entailment_judge import judge_claim, ig_reference_alignment, JUDGE_PROMPT

JUDGE_MODEL = "gpt-4o-mini"
EXTRACTION_MODEL = "gpt-4o-mini"
PILOT_SAMPLE_SEED = 20260914  # fixed seed so --limit draws a reproducible random sample, not just the first N records on disk

# (model, variant, version, dataset) -> path to the saved
# explanations_<variant>.json file. These are the ORIGINAL per-record files
# generate_explanations.py wrote -- read directly from their existing result
# directories, not re-downloaded or re-generated. v1 directories predate
# this evaluation upgrade; v2 directories were added for the prompt-fix
# experiments.
#
# The 4th tuple element (dataset) exists ONLY to keep dict keys unique: Yelp
# reuses the exact same (model, variant, version) strings as Amazon Beauty
# (same "gpt-4o-mini", same variant names, same "v2"), so without a 4th
# field, adding Yelp's entries would silently overwrite Beauty's (dict keys
# must be unique) rather than coexist with them. It is NOT needed downstream
# for correctness -- the resume/dedup key used while writing claims.jsonl is
# (model, variant, version, user_id), and Beauty's and Yelp's user_id
# namespaces never collide (different platforms entirely) -- it only
# disambiguates path lookups here.
RESULT_PATHS = {
    ("flan-t5-small", "raw_history", "v1", "beauty"): "results/amazon_beauty_dev/explanations_raw_history.json",
    ("flan-t5-small", "retrieval_only", "v1", "beauty"): "results/amazon_beauty_dev/explanations_retrieval_only.json",
    ("flan-t5-small", "attribution_retrieval", "v1", "beauty"): "results/amazon_beauty_dev/explanations_attribution_retrieval.json",
    ("flan-t5-base", "raw_history", "v1", "beauty"): "results/amazon_beauty_dev_flant5base/explanations_raw_history.json",
    ("flan-t5-base", "retrieval_only", "v1", "beauty"): "results/amazon_beauty_dev_flant5base/explanations_retrieval_only.json",
    ("flan-t5-base", "attribution_retrieval", "v1", "beauty"): "results/amazon_beauty_dev_flant5base/explanations_attribution_retrieval.json",
    ("gpt-4o-mini", "raw_history", "v1", "beauty"): "results/amazon_beauty_dev_openai/explanations_raw_history.json",
    ("gpt-4o-mini", "retrieval_only", "v1", "beauty"): "results/amazon_beauty_dev_openai/explanations_retrieval_only.json",
    ("gpt-4o-mini", "attribution_retrieval", "v1", "beauty"): "results/amazon_beauty_dev_openai/explanations_attribution_retrieval.json",
    ("flan-t5-small", "retrieval_only", "v2", "beauty"): "results/amazon_beauty_dev_flant5small_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("flan-t5-small", "attribution_retrieval", "v2", "beauty"): "results/amazon_beauty_dev_flant5small_v2/explanations_attribution_retrieval_v2.json",
    ("flan-t5-base", "retrieval_only", "v2", "beauty"): "results/amazon_beauty_dev_flant5base_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("flan-t5-base", "attribution_retrieval", "v2", "beauty"): "results/amazon_beauty_dev_flant5base_v2/explanations_attribution_retrieval_v2.json",
    ("gpt-4o-mini", "retrieval_only", "v2", "beauty"): "results/amazon_beauty_dev_openai_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("gpt-4o-mini", "attribution_retrieval", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2/explanations_attribution_retrieval_v2.json",
    ("gpt2", "retrieval_only", "v2", "beauty"): "results/amazon_beauty_dev_gpt2_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("gpt2", "attribution_retrieval", "v2", "beauty"): "results/amazon_beauty_dev_gpt2_v2/explanations_attribution_retrieval_v2.json",
    # Condition C ablation (evidence-count-controlled: topm=10, same v2 prompt
    # template as attribution_retrieval/v2 above) -- see
    # configs/beauty_dev_openai_v2_top10.yaml and
    # src/generate_explanations.py's attribution_retrieval_v2_top10 branch.
    # Missing-file SKIP below means this entry is harmless to add before the
    # generation run has actually produced the file.
    ("gpt-4o-mini", "attribution_retrieval_top10", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_top10/explanations_attribution_retrieval_v2_top10.json",
    # Condition D ablation: SAME ten items as Condition C above, with signed
    # attribution direction (SUPPORTS/OPPOSES/UNCLEAR) communicated to the
    # generator -- see configs/beauty_dev_openai_v2_top10_directional.yaml.
    ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_top10_directional/explanations_attribution_retrieval_v2_top10_directional.json",
    # Completes the 2x2 ablation: SAME 3 items as B, direction labels added.
    # See configs/beauty_dev_openai_v2_directional.yaml.
    ("gpt-4o-mini", "attribution_retrieval_directional", "v2", "beauty"): "results/amazon_beauty_dev_openai_v2_directional/explanations_attribution_retrieval_v2_directional.json",

    # Yelp (second dataset) -- same five gpt-4o-mini/v2 arms as Amazon Beauty
    # above, same prompt templates and generate_explanations.py branches, see
    # configs/yelp_dev_openai_retrieval_only_v2.yaml, yelp_dev_openai_v2.yaml,
    # yelp_dev_openai_v2_top10.yaml, yelp_dev_openai_v2_top10_directional.yaml,
    # yelp_dev_openai_v2_directional.yaml. Paths confirmed to exist on disk
    # before being added here (all 5 generation runs completed).
    ("gpt-4o-mini", "retrieval_only", "v2", "yelp"): "results/yelp_dev_openai_retrieval_only_v2/explanations_retrieval_only_v2.json",
    ("gpt-4o-mini", "attribution_retrieval", "v2", "yelp"): "results/yelp_dev_openai_v2/explanations_attribution_retrieval_v2.json",
    ("gpt-4o-mini", "attribution_retrieval_top10", "v2", "yelp"): "results/yelp_dev_openai_v2_top10/explanations_attribution_retrieval_v2_top10.json",
    ("gpt-4o-mini", "attribution_retrieval_top10_directional", "v2", "yelp"): "results/yelp_dev_openai_v2_top10_directional/explanations_attribution_retrieval_v2_top10_directional.json",
    ("gpt-4o-mini", "attribution_retrieval_directional", "v2", "yelp"): "results/yelp_dev_openai_v2_directional/explanations_attribution_retrieval_v2_directional.json",

    # Yelp v1 (pre-refinement prompt) -- "before" arm of the prompt-refinement
    # comparison (G_prompt/UPR_pooled v1 vs v2, Table 4.4 equivalent). See
    # configs/yelp_dev_openai_v1.yaml. Mirrors Beauty's gpt-4o-mini v1 entries
    # above exactly (same path/filename convention), minus "none"/"raw_history"
    # which that config omits.
    ("gpt-4o-mini", "retrieval_only", "v1", "yelp"): "results/yelp_dev_openai_v1/explanations_retrieval_only.json",
    ("gpt-4o-mini", "attribution_retrieval", "v1", "yelp"): "results/yelp_dev_openai_v1/explanations_attribution_retrieval.json",

    # Matched evidence-count controls (recent_3/recent_10): isolate SELECTION
    # METHOD (recency vs. IG magnitude) from evidence count by fixing count
    # and swapping only the selection rule, against attribution_retrieval
    # (B/IG-3) and attribution_retrieval_top10 (C/IG-10) respectively. See
    # configs/beauty_dev_openai_recent{3,10}.yaml, configs/yelp_dev_openai_
    # recent{3,10}.yaml, and src/generate_explanations.py's recent_3/
    # recent_10 branches. Variant key is bare "recent_3"/"recent_10" (no
    # "_v2" suffix in the raw variant string, same as e.g.
    # "attribution_retrieval_top10" above) -- version="v2" so
    # _prompt_variant() appends "_v2" for prompt-regex matching, and
    # evidence_registry.py's _base_variant() strips it back off to match
    # the "recent_3"/"recent_10" keys added to _RAW_HISTORY_RECORD_VARIANTS
    # there.
    ("gpt-4o-mini", "recent_3", "v2", "beauty"): "results/amazon_beauty_dev_openai_recent3/explanations_recent_3.json",
    ("gpt-4o-mini", "recent_10", "v2", "beauty"): "results/amazon_beauty_dev_openai_recent10/explanations_recent_10.json",
    ("gpt-4o-mini", "recent_3", "v2", "yelp"): "results/yelp_dev_openai_recent3/explanations_recent_3.json",
    ("gpt-4o-mini", "recent_10", "v2", "yelp"): "results/yelp_dev_openai_recent10/explanations_recent_10.json",
}


def _prompt_variant(variant: str, version: str) -> str:
    return f"{variant}_v2" if version == "v2" else variant


def _evidence_equivalent(a: List[Dict], b: List[Dict]) -> bool:
    """True only if two evidence lists have IDENTICAL composition -- the same
    (item_id, text) pairs, order-independent. Used to decide whether a
    second (prompt) judge call would be redundant with the first (record)
    one.

    Deliberately stricter than a text-only comparison (flagged on review):
    comparing just the multiset of non-empty text would call two views
    "equivalent" even when one carries additional bare-ID-only entries
    (item_id set, text empty) that the other lacks -- e.g. record evidence
    with 3 full-text items vs. prompt evidence with those same 3 texts plus
    2 more bare IDs. Those extra bare IDs can still support a narrow
    history-membership claim (see entailment_judge.py rubric rule 5) that a
    text-only match would silently skip judging for. Comparing full
    (item_id, text) pairs makes any such composition difference force a
    real second call instead.
    """
    def _key(evidence_list):
        # item_id is normalized None -> "" before sorting: target_metadata
        # entries never carry an item_id key (bare `None`) while sibling
        # target_evidence entries carry real string item_ids, and sorting a
        # list that mixes None and str in tuple position 0 raises
        # "'<' not supported between instances of 'NoneType' and 'str'".
        # "" and None both mean "no item id" for this comparison, so
        # collapsing them is lossless here.
        return sorted((e.get("item_id") or "", e.get("text", "")) for e in evidence_list)
    return _key(a) == _key(b)


def _evidence_summary(evidence: List[Dict]) -> str:
    """Compact, human-readable rendering of an evidence list, stored
    alongside each claim's judgement so a later human-validation pass can
    see exactly what the judge saw without needing to recompute evidence
    from the original explanation files."""
    texts = [e["text"] for e in evidence if e.get("text")]
    return " | ".join(t[:300] for t in texts) if texts else "(none available)"


def judge_claim_both_views(client, claim_text: str, claim_type: str, evidence_record: Dict) -> Dict:
    """Returns {"record": {...}, "prompt": {...}} judge outputs, each also
    carrying the evidence text actually shown for that view (for later
    human validation -- see module docstring). Skips the second API call
    (copies the first result) only when record and prompt evidence have
    identical (item_id, text) composition -- see _evidence_equivalent.
    """
    if claim_type == "target_product":
        record_evidence = evidence_record["target_evidence"] + [evidence_record["target_metadata_record"]]
        prompt_evidence = evidence_record["target_evidence"] + [evidence_record["target_metadata_prompt"]]
    else:
        record_evidence = evidence_record["user_evidence_record"]
        prompt_evidence = evidence_record["user_evidence_prompt"]

    record_judgement = judge_claim(client, claim_text, claim_type, record_evidence, model=JUDGE_MODEL)
    record_judgement["evidence_text"] = _evidence_summary(record_evidence)

    if _evidence_equivalent(record_evidence, prompt_evidence):
        prompt_judgement = dict(record_judgement)
    else:
        prompt_judgement = judge_claim(client, claim_text, claim_type, prompt_evidence, model=JUDGE_MODEL)
        prompt_judgement["evidence_text"] = _evidence_summary(prompt_evidence)

    return {"record": record_judgement, "prompt": prompt_judgement}


def process_explanation(client, record: Dict, model: str, variant: str, version: str, evidence_index: EvidenceIndex) -> List[Dict]:
    prompt_variant = _prompt_variant(variant, version)
    evidence_record = build_evidence_record(record, prompt_variant, evidence_index)
    influential_ids = set(record.get("influential_item_ids", []))

    claims = extract_claims(client, record["explanation"], model=EXTRACTION_MODEL)
    out = []
    for claim in claims:
        judged = judge_claim_both_views(client, claim["claim_text"], claim["claim_type"], evidence_record)
        rj, pj = judged["record"], judged["prompt"]

        cited_item_id = None
        source_evidence = evidence_record["user_evidence_record"] if claim["claim_type"] != "target_product" else evidence_record["target_evidence"]
        if rj["evidence_id"]:
            for e in source_evidence:
                if e["id"] == rj["evidence_id"]:
                    cited_item_id = e.get("item_id")
                    break

        ig_aligned = None
        if claim["claim_type"] == "causal_connection":
            ig_aligned = ig_reference_alignment(cited_item_id, influential_ids)

        out.append({
            "status": "ok",
            "model": model, "variant": variant, "version": version,
            "user_id": record["user_id"], "target_item_id": record["target_item_id"],
            "claim_text": claim["claim_text"], "claim_type": claim["claim_type"],
            "judgement_record": rj["judgement"], "evidence_id_record": rj["evidence_id"], "evidence_id_valid_record": rj["evidence_id_valid"],
            "judgement_prompt": pj["judgement"], "evidence_id_prompt": pj["evidence_id"], "evidence_id_valid_prompt": pj["evidence_id_valid"],
            "rationale_record": rj["rationale"], "rationale_prompt": pj["rationale"],
            "evidence_text_record": rj["evidence_text"], "evidence_text_prompt": pj["evidence_text"],
            "cited_item_id": cited_item_id, "ig_reference_aligned": ig_aligned,
        })
    return out


def _status_record(model, variant, version, record, reason: str) -> Dict:
    return {
        "status": reason, "model": model, "variant": variant, "version": version,
        "user_id": record["user_id"], "target_item_id": record.get("target_item_id"),
        "claim_text": None, "claim_type": None,
        "judgement_record": None, "judgement_prompt": None,
    }


def write_manifest(out_path: Path) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "judge_model": JUDGE_MODEL,
        "extraction_model": EXTRACTION_MODEL,
        "extraction_prompt_sha256": hashlib.sha256(EXTRACTION_PROMPT.encode()).hexdigest(),
        "judge_prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote run manifest (judge/extraction model + prompt hashes) to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="cap explanations PER (model,variant,version) group, for smoke-testing/piloting")
    parser.add_argument("--user_ids", default=None, help="comma-separated user_ids to force-include (in addition to --limit) in every group that contains them, for a curated pilot covering known-interesting cases")
    args = parser.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it in this shell before running.")
    from openai import OpenAI
    client = OpenAI()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evidence_index = EvidenceIndex(cfg)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(out_path)

    forced_ids = set(x.strip() for x in args.user_ids.split(",")) if args.user_ids else set()

    done_explanations = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done_explanations.add((r["model"], r["variant"], r["version"], r["user_id"]))
        print(f"Resuming: {len(done_explanations)} explanations already recorded in {out_path}")

    write_lock = threading.Lock()
    out_file = open(out_path, "a")

    def handle(model, variant, version, record):
        key = (model, variant, version, record["user_id"])
        if key in done_explanations:
            return 0, "skipped"
        try:
            claim_records = process_explanation(client, record, model, variant, version, evidence_index)
        except Exception as e:
            with write_lock:
                out_file.write(json.dumps(_status_record(model, variant, version, record, f"error: {type(e).__name__}: {e}")) + "\n")
                out_file.flush()
            print(f"ERROR processing {key}: {e}")
            return 0, "error"
        with write_lock:
            if not claim_records:
                out_file.write(json.dumps(_status_record(model, variant, version, record, "ok_no_claims")) + "\n")
            else:
                for cr in claim_records:
                    out_file.write(json.dumps(cr) + "\n")
            out_file.flush()
        return len(claim_records), "ok"

    total_claims = 0
    status_counts: Dict[str, int] = {}
    for (model, variant, version, dataset), path in RESULT_PATHS.items():
        if not Path(path).exists():
            print(f"SKIP (file not found): {dataset}/{model}/{variant}/{version} -> {path}")
            continue
        records = json.load(open(path))
        if args.limit or forced_ids:
            forced = [r for r in records if r["user_id"] in forced_ids]
            rest = [r for r in records if r["user_id"] not in forced_ids]
            if args.limit:
                # random, not "first N on disk" -- a file-order sample can be
                # systematically unrepresentative (e.g. sorted by user_id).
                # A fixed seed keeps the pilot reproducible.
                rest = random.Random(PILOT_SAMPLE_SEED).sample(rest, min(args.limit, len(rest)))
            records = forced + rest
        print(f"Processing {dataset}/{model}/{variant}/{version}: {len(records)} explanations ({path})")

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(handle, model, variant, version, r) for r in records]
            for fut in as_completed(futures):
                n, status = fut.result()
                total_claims += n
                status_counts[status] = status_counts.get(status, 0) + 1

    out_file.close()
    print(f"Done. Total new claim records written: {total_claims}")
    print(f"Explanation outcomes: {status_counts}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
