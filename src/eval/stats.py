# file: src/eval/stats.py
"""
Statistical testing utilities (methodology, "Statistical testing"):
  - Wilcoxon signed-rank test for paired comparisons between two variants
    evaluated over the same users/seeds.
  - Friedman test + Holm-corrected pairwise post hoc comparisons when more
    than two variants are compared simultaneously.
  - Bootstrap confidence intervals for a single metric's mean.

These are intentionally thin wrappers around scipy: the methodology chapter
asks for evidence that observed gains are stable across seeds/splits rather
than an artifact of one run, not a bespoke statistics implementation.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats as scipy_stats


def wilcoxon_test(scores_a: Sequence[float], scores_b: Sequence[float]) -> Dict[str, float]:
    """Paired, nonparametric test for whether variant A differs from variant B."""
    a, b = np.asarray(scores_a), np.asarray(scores_b)
    if len(a) != len(b):
        raise ValueError("scores_a and scores_b must be paired and equal length")
    if np.allclose(a, b):
        return {"statistic": 0.0, "p_value": 1.0}
    statistic, p_value = scipy_stats.wilcoxon(a, b)
    return {"statistic": float(statistic), "p_value": float(p_value)}


def holm_correction(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down correction for a family of p-values."""
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        corrected = (n - rank) * p_values[idx]
        running_max = max(running_max, corrected)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()


def friedman_holm_test(variant_scores: Dict[str, Sequence[float]]) -> Dict:
    """
    variant_scores: mapping variant_name -> per-user (or per-seed) scores,
    all aligned on the same index (same users/seeds in the same order).
    Runs a Friedman test across all variants, then Holm-corrected pairwise
    Wilcoxon tests between every pair of variants.
    """
    names = list(variant_scores.keys())
    matrix = np.array([variant_scores[n] for n in names])  # [n_variants, n_samples]
    friedman_stat, friedman_p = scipy_stats.friedmanchisquare(*matrix)

    pairs = list(combinations(names, 2))
    raw_p = []
    pair_stats = []
    for a, b in pairs:
        res = wilcoxon_test(variant_scores[a], variant_scores[b])
        raw_p.append(res["p_value"])
        pair_stats.append((a, b, res["statistic"]))

    adjusted_p = holm_correction(raw_p)
    pairwise = [
        {"variant_a": a, "variant_b": b, "statistic": stat, "p_value": p_raw, "p_value_holm": p_adj}
        for (a, b, stat), p_raw, p_adj in zip(pair_stats, raw_p, adjusted_p)
    ]
    return {
        "friedman_statistic": float(friedman_stat),
        "friedman_p_value": float(friedman_p),
        "pairwise": pairwise,
    }


def mcnemar_test(before: Sequence[bool], after: Sequence[bool]) -> Dict:
    """
    Paired binary before/after comparison (e.g. "was this explanation's
    personalization claim unsupported?", v1 vs v2 prompt, same users) --
    the appropriate test here is McNemar's, not Wilcoxon, since the outcome
    is a binary flip, not a continuous score. Reports the full 2x2
    transition table (not just the p-value), since the direction of
    discordant pairs is the finding: many v1-unsupported cases flipping to
    v2-supported (c), with few v2 regressions (b), is a real improvement;
    a similar c and b with the same overall rate is not, even at identical
    marginal totals. Uses the exact binomial test on discordant pairs
    (appropriate at this sample size; the chi-square approximation needs
    larger b+c than a 100-user comparison reliably gives).
    """
    before, after = list(before), list(after)
    if len(before) != len(after):
        raise ValueError("before and after must be paired and equal length")
    a = sum(1 for x, y in zip(before, after) if x and y)
    b = sum(1 for x, y in zip(before, after) if x and not y)  # supported -> unsupported (regression)
    c = sum(1 for x, y in zip(before, after) if not x and y)  # unsupported -> supported (improvement)
    d = sum(1 for x, y in zip(before, after) if not x and not y)
    n_discordant = b + c
    p_value = 1.0 if n_discordant == 0 else float(scipy_stats.binomtest(min(b, c), n_discordant, 0.5).pvalue)
    return {
        "table": {"both_true": a, "true_to_false": b, "false_to_true": c, "both_false": d},
        "n_discordant": n_discordant,
        "p_value": p_value,
    }


def bootstrap_ci(values: Sequence[float], n_resamples: int = 1000, alpha: float = 0.05, seed: int = 42) -> Dict[str, float]:
    """Percentile bootstrap CI for the mean of `values`."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if len(values) == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    means = np.empty(n_resamples)
    n = len(values)
    for i in range(n_resamples):
        sample = values[rng.integers(0, n, size=n)]
        means[i] = sample.mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"mean": float(values.mean()), "ci_low": float(lo), "ci_high": float(hi)}


def summarize_across_seeds(seed_results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """seed_results: one metrics dict per random seed. Returns mean/std per metric key."""
    if not seed_results:
        return {}
    keys = seed_results[0].keys()
    summary = {}
    for k in keys:
        vals = np.array([r[k] for r in seed_results if k in r], dtype=float)
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return summary
