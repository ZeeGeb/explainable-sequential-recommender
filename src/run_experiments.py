# file: src/run_experiments.py
"""
Top-level orchestrator for the full experiment suite described in the
methodology chapter. Ties together the modular pipeline:

  1. Recommendation-accuracy comparison across backbones
     (Popularity sanity check, BERT4Rec, SASRec) -> src/train.py
  2. Explanation ablation across evidence-selection strategies
     (raw_history, retrieval_only, attribution_retrieval) -> src/generate_explanations.py
  3. Statistical significance testing across seeds/users -> src/eval/stats.py

Produces a single consolidated results/<dataset>/final_report.json that the
analysis notebook (notebooks/run_experiment.ipynb) loads directly, plus the
intermediate per-stage artifacts each module already writes on its own
(ranking_<backbone>.json, explanations_<variant>.json, explanation_summary.json,
faithfulness_counterfactual.json).

This script trains real models end to end and will take a while on a full
dataset; for a first pass, point --config at a config whose processed_csv was
built from a subsampled download (see README.md) and/or reduce
training.epochs and explanation.num_eval_users in the yaml.

Usage:
    python -m src.run_experiments --config configs/beauty.yaml
    python -m src.run_experiments --config configs/beauty.yaml --skip_explanations
    python -m src.run_experiments --config configs/beauty.yaml --backbones sasrec popularity
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import yaml

from src.train import train_backbone
from src.generate_explanations import run as run_explanations
from src.eval.stats import friedman_holm_test, wilcoxon_test


def compare_backbones(cfg: Dict, backbones: List[str], device: str) -> Dict:
    results = {}
    for backbone in backbones:
        print(f"\n=== Training backbone: {backbone} ===")
        results[backbone] = train_backbone(cfg, backbone, device)

    comparison = {b: r["summary"] for b, r in results.items()}

    significance = None
    if len(backbones) >= 2:
        k = cfg["eval"]["ranking_k"]
        metric_key = f"NDCG@{k}"
        # per-seed paired scores, aligned by seed order (same cfg.training.seeds for every backbone)
        variant_scores = {
            b: [seed_metrics[metric_key] for seed_metrics in results[b]["per_seed"]]
            for b in backbones
        }
        if len(backbones) == 2:
            a, b = backbones
            significance = {"metric": metric_key, **wilcoxon_test(variant_scores[a], variant_scores[b])}
        else:
            significance = {"metric": metric_key, **friedman_holm_test(variant_scores)}

    return {"per_backbone": comparison, "significance": significance}


def explanation_significance(results_dir: Path, variants: List[str]) -> Dict:
    """Paired tests across explanation variants, using per-user groundedness / unsupported-claim-rate arrays."""
    per_variant_records = {}
    for v in variants:
        path = results_dir / f"explanations_{v}.json"
        if not path.exists():
            return {}
        with open(path) as f:
            per_variant_records[v] = json.load(f)

    lengths = {len(r) for r in per_variant_records.values()}
    if len(lengths) != 1 or 0 in lengths:
        return {"error": "explanation variants have misaligned or empty sample counts, skipping significance test"}

    out = {}
    for metric in ["groundedness", "unsupported_claim_rate", "citation_precision"]:
        scores = {v: [rec[metric] for rec in per_variant_records[v]] for v in variants}
        out[metric] = friedman_holm_test(scores) if len(variants) > 2 else wilcoxon_test(*scores.values())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--backbones", nargs="+", default=["popularity", "bert4rec", "sasrec"])
    parser.add_argument("--skip_explanations", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    report: Dict = {"dataset": cfg["dataset"]["name"], "device": device}

    print("\n########## STAGE 1: Recommendation accuracy across backbones ##########")
    # "sasrec" must be trained here (and last, so its checkpoint is the one on
    # disk) since generate_explanations.py loads the SASRec checkpoint for attribution.
    backbones = [b for b in args.backbones if b != "sasrec"] + (["sasrec"] if "sasrec" in args.backbones else [])
    report["ranking_comparison"] = compare_backbones(cfg, backbones, device)

    if not args.skip_explanations:
        print("\n########## STAGE 2: Explanation ablation (attribution + retrieval) ##########")
        run_explanations(cfg)

        with open(results_dir / "explanation_summary.json") as f:
            report["explanation_summary"] = json.load(f)
        with open(results_dir / "faithfulness_counterfactual.json") as f:
            cf_records = json.load(f)
        report["faithfulness_counterfactual_mean_relative_score_drop"] = (
            sum(r["relative_score_drop"] for r in cf_records) / len(cf_records) if cf_records else None
        )

        print("\n########## STAGE 3: Statistical significance across explanation variants ##########")
        variants = [v for v in cfg["explanation"]["variants"] if v != "none"]
        report["explanation_significance"] = explanation_significance(results_dir, variants)

    with open(results_dir / "final_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved consolidated report to {results_dir / 'final_report.json'}")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
