# file: src/eval/compare_variants.py
"""
CLI for comparing 2+ explanation-variant result sets on a single metric.

Thesis Sec 3.8.6 specifies that statistical comparisons use a Wilcoxon
signed-rank test for paired two-condition comparisons, or a Friedman test
with Holm-corrected pairwise comparisons for 3+ conditions -- and explicitly
requires reporting "effect size or confidence intervals... rather than
p-values in isolation." The significance tests run earlier in this project
(ad hoc heredoc scripts against the saved explanations_*.json files) covered
the test itself but not that CI requirement -- this makes both a permanent,
reusable part of the codebase instead of another one-off script, reusing
bootstrap_ci() (src/eval/stats.py), which already existed and was unused.

Does not require regenerating any explanations: operates entirely on the
already-saved explanations_<variant>.json files from a generate_explanations.py
run, aligning records by user_id.

Usage (two groups -> Wilcoxon + bootstrap CIs):
    python -m src.eval.compare_variants \\
        --files results/A/explanations_retrieval_only.json results/A/explanations_attribution_retrieval.json \\
        --labels retrieval_only attribution_retrieval \\
        --metric groundedness

Usage (3+ groups -> Friedman + Holm-corrected pairwise + bootstrap CIs):
    python -m src.eval.compare_variants \\
        --files results/w1/explanations_attribution_retrieval.json \\
                results/w2/explanations_attribution_retrieval.json \\
                results/w3/explanations_attribution_retrieval.json \\
                results/w4/explanations_attribution_retrieval.json \\
        --labels w1_current w2_balanced w3_history_heavy w4_ig_only \\
        --metric groundedness
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

from src.eval.stats import wilcoxon_test, friedman_holm_test, bootstrap_ci


def _load_scores(path: str, metric: str) -> Dict[str, float]:
    with open(path) as f:
        records = json.load(f)
    return {r["user_id"]: r[metric] for r in records}


def compare(
    files: List[str], labels: List[str], metric: str,
    n_resamples: int = 1000, alpha: float = 0.05,
) -> Dict:
    if len(files) != len(labels) or len(files) < 2:
        raise ValueError("Need matching --files/--labels, at least 2 of each")

    by_label = {label: _load_scores(path, metric) for label, path in zip(labels, files)}
    common_users = sorted(set.intersection(*[set(d.keys()) for d in by_label.values()]))
    if not common_users:
        raise ValueError("No users in common across all provided files -- check they're from comparable runs")

    group_scores = {label: [by_label[label][u] for u in common_users] for label in labels}
    group_cis = {
        label: bootstrap_ci(scores, n_resamples=n_resamples, alpha=alpha)
        for label, scores in group_scores.items()
    }

    result = {
        "metric": metric,
        "n_common_users": len(common_users),
        "group_bootstrap_ci": group_cis,
    }

    if len(labels) == 2:
        a, b = labels
        result["wilcoxon"] = wilcoxon_test(group_scores[a], group_scores[b])
        diffs = [x - y for x, y in zip(group_scores[a], group_scores[b])]
        result["paired_difference_label"] = f"{a} - {b}"
        result["paired_difference_bootstrap_ci"] = bootstrap_ci(diffs, n_resamples=n_resamples, alpha=alpha)
    else:
        result["friedman_holm"] = friedman_holm_test(group_scores)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--metric", default="groundedness")
    parser.add_argument("--n_resamples", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    result = compare(args.files, args.labels, args.metric, args.n_resamples, args.alpha)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
