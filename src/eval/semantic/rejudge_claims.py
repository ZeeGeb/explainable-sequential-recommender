# file: src/eval/semantic/rejudge_claims.py
"""
Re-judges EXISTING extracted claims from a prior claims.jsonl run under the
CURRENT judge configuration (JUDGE_PROMPT in entailment_judge.py -- Rule 7
as of its adoption), WITHOUT re-running claim extraction.

Built specifically for the Rule 7 full-dataset evaluation, per explicit
requirement: any difference between the v1 and Rule 7 results must be
attributable to the judge prompt alone, not to extraction non-determinism
(claim_extraction.py's GPT-4o-mini call is not guaranteed byte-identical
across two separate runs even at temperature 0 -- a fresh run_claim_
evaluation.py pass would re-extract AND re-judge, conflating the two).

Reuses judge_claim_both_views() and build_evidence_record() exactly as
run_claim_evaluation.py does for the judging step -- the only difference is
where the (claim_text, claim_type) pairs come from: read from an existing
claims.jsonl's "ok" status lines, grouped back up by explanation, instead
of a fresh extract_claims() call. ig_reference_alignment() is recomputed
the same way too, since evidence (and therefore cited_item_id) can
genuinely differ between judge versions.

Two safeguards, both load-bearing:
  1. --output must be a path different from --claims -- the input file is
     opened read-only and is never written to, so the original v1 results
     always remain intact regardless of what happens with the rerun.
  2. Explanations with status "ok_no_claims" or "error: ..." in the input
     are carried through to the output UNCHANGED (same status, no new
     judge calls) rather than silently dropped -- the output file's
     per-group denominators (explanation_validity_rate etc.) must still
     sum to the same total attempted count as the original run.

Resumable and concurrent, same pattern as run_claim_evaluation.py (skips
explanations already present in --output on restart).

Usage:
    python -m src.eval.semantic.rejudge_claims \\
        --claims results/semantic_eval/claims.jsonl \\
        --config configs/beauty_dev.yaml \\
        --output results/semantic_eval/claims_rule7.jsonl \\
        --workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.eval.semantic.evidence_registry import EvidenceIndex, build_evidence_record
from src.eval.semantic.entailment_judge import ig_reference_alignment, JUDGE_PROMPT
from src.eval.semantic.run_claim_evaluation import RESULT_PATHS, _prompt_variant, judge_claim_both_views


def load_existing_claims(path: str) -> Dict:
    """Groups an existing claims.jsonl by (model, variant, version, user_id).
    Returns {key: {"status": str, "target_item_id": ..., "claims": [{"claim_text","claim_type"}, ...]}}.
    "status" and "target_item_id" are read from any line for that
    explanation (identical across all of an explanation's lines by
    construction); "claims" is only populated for status=="ok".
    """
    by_explanation: Dict = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["model"], r["variant"], r["version"], r["user_id"])
            entry = by_explanation.setdefault(key, {"status": r["status"], "target_item_id": r.get("target_item_id"), "claims": []})
            if r["status"] == "ok":
                entry["claims"].append({"claim_text": r["claim_text"], "claim_type": r["claim_type"]})
    return by_explanation


def rejudge_explanation(client, record: Dict, claims: List[Dict], model: str, variant: str, version: str, evidence_index: EvidenceIndex) -> List[Dict]:
    """Same structure as run_claim_evaluation.py's process_explanation(),
    minus the extract_claims() call -- claims are passed in verbatim from
    the prior run instead.
    """
    prompt_variant = _prompt_variant(variant, version)
    evidence_record = build_evidence_record(record, prompt_variant, evidence_index)
    influential_ids = set(record.get("influential_item_ids", []))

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


def _passthrough_status_record(model: str, variant: str, version: str, user_id: str, target_item_id, status: str) -> Dict:
    """Carries forward an "ok_no_claims"/"error: ..." explanation unchanged
    -- there is nothing to rejudge, but it must still count toward the
    group's denominator in the output file the same way it did in the
    input file.
    """
    return {
        "status": status, "model": model, "variant": variant, "version": version,
        "user_id": user_id, "target_item_id": target_item_id,
        "claim_text": None, "claim_type": None,
        "judgement_record": None, "judgement_prompt": None,
    }


def write_manifest(out_path: Path, source_claims_path: str) -> None:
    manifest = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_claims_file": source_claims_path,
        "judge_model": "gpt-4o-mini",
        "judge_prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
        "note": "Claims reused verbatim from source_claims_file -- no re-extraction performed.",
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote run manifest (judge prompt hash + source file) to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", required=True, help="existing claims.jsonl to re-judge (read-only, never modified)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dataset", default="beauty",
                         help="which dataset's RESULT_PATHS entries to look up source records from "
                              "(run_claim_evaluation.py's RESULT_PATHS is keyed by (model, variant, version, "
                              "dataset) specifically so Beauty and Yelp can coexist -- this flag is the 4th "
                              "field). Default 'beauty' preserves every prior invocation of this script "
                              "unchanged; pass --dataset yelp when rejudging Yelp claims.")
    parser.add_argument("--variants", default=None,
                         help="comma-separated variant names to scope this rejudge pass to (e.g. "
                              "'attribution_retrieval_top10,attribution_retrieval_top10_directional,"
                              "attribution_retrieval_directional'), matching the claims.jsonl 'variant' "
                              "field exactly. Default: every variant in --claims. Use this to fix a bug "
                              "affecting only specific groups (e.g. the evidence_registry.py base_variant "
                              "matching fix) without re-judging -- and re-billing -- every other group's "
                              "already-correct claims. Explanations OUTSIDE this filter are not written to "
                              "--output at all (not even passthrough) -- this output is a PATCH for the "
                              "filtered groups, not a full replacement file; splice its lines into the "
                              "original claims file in place of that file's lines for these same variants.")
    args = parser.parse_args()

    if Path(args.output).resolve() == Path(args.claims).resolve():
        raise SystemExit("--output must differ from --claims -- refusing to overwrite the source file.")

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Export it in this shell before running.")
    from openai import OpenAI
    client = OpenAI()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    evidence_index = EvidenceIndex(cfg)

    by_explanation = load_existing_claims(args.claims)

    if args.variants:
        wanted = set(v.strip() for v in args.variants.split(","))
        before = len(by_explanation)
        by_explanation = {k: v for k, v in by_explanation.items() if k[1] in wanted}
        print(f"--variants filter {sorted(wanted)}: {before} -> {len(by_explanation)} explanations in scope "
              f"(everything else in {args.claims} is left out of {args.output} entirely -- this is a patch, "
              f"not a full replacement; see --variants help text).")

    n_ok = sum(1 for e in by_explanation.values() if e["status"] == "ok")
    n_other = len(by_explanation) - n_ok
    print(f"Loaded {len(by_explanation)} explanations from {args.claims} ({n_ok} with claims to rejudge, "
          f"{n_other} ok_no_claims/error to carry through unchanged)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(out_path, args.claims)

    done_explanations = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                done_explanations.add((r["model"], r["variant"], r["version"], r["user_id"]))
        print(f"Resuming: {len(done_explanations)} explanations already recorded in {out_path}")

    # Load each needed source record once per (model, variant, version) group.
    record_cache: Dict = {}

    def _get_record(model: str, variant: str, version: str, user_id: str) -> Optional[Dict]:
        group = (model, variant, version, args.dataset)
        if group not in record_cache:
            path = RESULT_PATHS.get(group)
            record_cache[group] = {r["user_id"]: r for r in json.load(open(path, encoding="utf-8"))} if path else {}
        return record_cache[group].get(user_id)

    write_lock = threading.Lock()
    out_file = open(out_path, "a")

    def handle(key, entry):
        model, variant, version, user_id = key
        if key in done_explanations:
            return 0, "skipped"
        if entry["status"] != "ok":
            with write_lock:
                out_file.write(json.dumps(_passthrough_status_record(model, variant, version, user_id, entry["target_item_id"], entry["status"])) + "\n")
                out_file.flush()
            return 0, "passthrough"
        record = _get_record(model, variant, version, user_id)
        if record is None:
            print(f"WARNING: source record not found for {key}, skipping")
            return 0, "missing_source"
        try:
            claim_records = rejudge_explanation(client, record, entry["claims"], model, variant, version, evidence_index)
        except Exception as e:
            with write_lock:
                out_file.write(json.dumps(_passthrough_status_record(model, variant, version, user_id, entry["target_item_id"], f"error: {type(e).__name__}: {e}")) + "\n")
                out_file.flush()
            print(f"ERROR rejudging {key}: {e}")
            return 0, "error"
        with write_lock:
            for cr in claim_records:
                out_file.write(json.dumps(cr) + "\n")
            out_file.flush()
        return len(claim_records), "ok"

    total_claims = 0
    status_counts: Dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(handle, key, entry) for key, entry in by_explanation.items()]
        for fut in as_completed(futures):
            n, status = fut.result()
            total_claims += n
            status_counts[status] = status_counts.get(status, 0) + 1

    out_file.close()
    print(f"Done. Total claim records written: {total_claims}")
    print(f"Explanation outcomes: {status_counts}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
