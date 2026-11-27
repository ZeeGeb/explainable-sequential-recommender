# file: src/eval/extractiveness.py
"""
Two DIFFERENT extractiveness measures live here, deliberately kept separate:

1. `extractiveness_score()` (6-gram verbatim overlap) -- a cheap, custom
   diagnostic, NOT a published metric. It powers the post-generation quality
   gate's decoding-time decision (src/explain/quality_gate.py: regenerate if
   extractiveness > 0.5). It must stay separate from the metric used to
   SCIENTIFICALLY EVALUATE whether the gate improved synthesis: if the same
   number were both the optimization target and the evaluation criterion,
   "the gate improved extractiveness" would be true by construction, not a
   finding. Use this one only for the gate, or as a quick diagnostic.

2. `extractive_coverage_density()` -- the literature-anchored evaluation
   metric, following Grusky et al. 2018 ("Newsroom: A Dataset of 1.3 Million
   Summaries with Diverse Extractive Strategies", NAACL). For each position
   in the generated text, greedily find the longest contiguous match in the
   source ("extractive fragments"), then:
     coverage = (1/|generated|) * sum(|fragment|)       -- what fraction of
       the output is copied in SOME contiguous span (any length)
     density  = (1/|generated|) * sum(|fragment|^2)     -- whether copying
       happens in long verbatim chunks (high density) or many short,
       possibly-coincidental overlaps (low density, same coverage)
   This is the metric to report as the thesis's primary, citable
   extractiveness measure; `extractiveness_score()` stays as the gate's
   internal, independent decoding-time criterion.

Both were introduced after inspecting real generated text found explanations
were frequently near-verbatim extracts of marketing copy, item titles, or
other users' reviews rather than personalized synthesis, and the copy rate
*increased* from raw_history to attribution_retrieval (better evidence made
the model quote more, not synthesize more). Neither distinguishes a
genuinely synthesized, grounded explanation from a copied one on its own --
pair with groundedness (src/eval/groundedness.py), not read in isolation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

_WORD_RE = re.compile(r"[a-zA-Z]+")


def _ngrams(text: str, n: int = 6) -> Set[Tuple[str, ...]]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def extractiveness_score(explanation: str, source_text: str, n: int = 6) -> float:
    """Fraction of the explanation's n-grams that appear verbatim in source_text.
    Custom decoding-time diagnostic for the quality gate -- see module docstring
    for why this must stay separate from the scientific evaluation metric."""
    exp_grams = _ngrams(explanation, n)
    if not exp_grams:
        return 0.0
    src_grams = _ngrams(source_text, n)
    return len(exp_grams & src_grams) / len(exp_grams)


def corpus_extractiveness(explanations: List[str], source_texts: List[str], n: int = 6) -> Dict[str, float]:
    if len(explanations) != len(source_texts):
        raise ValueError("explanations and source_texts must be the same length")
    if not explanations:
        return {"mean_extractiveness": 0.0, "pct_high_copy": 0.0, "pct_novel": 0.0}
    scores = [extractiveness_score(e, s, n) for e, s in zip(explanations, source_texts)]
    return {
        "mean_extractiveness": sum(scores) / len(scores),
        "pct_high_copy": sum(1 for s in scores if s > 0.5) / len(scores),
        "pct_novel": sum(1 for s in scores if s == 0.0) / len(scores),
    }


def _tokenize(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _extractive_fragments(summary_tokens: List[str], text_tokens: List[str]) -> List[List[str]]:
    """Greedy longest-common-substring fragment extraction, following Grusky
    et al. 2018's algorithm exactly: at each position in the summary, find the
    longest contiguous run starting there that also appears contiguously in
    the source text, emit it as one fragment, and continue from the position
    right after it."""
    fragments: List[List[str]] = []
    i, summary_len, text_len = 0, len(summary_tokens), len(text_tokens)
    while i < summary_len:
        best_fragment: List[str] = []
        j = 0
        while j < text_len:
            if summary_tokens[i] == text_tokens[j]:
                k = 0
                while i + k < summary_len and j + k < text_len and summary_tokens[i + k] == text_tokens[j + k]:
                    k += 1
                if k > len(best_fragment):
                    best_fragment = summary_tokens[i:i + k]
                j += k if k > 0 else 1
            else:
                j += 1
        if best_fragment:
            fragments.append(best_fragment)
            i += len(best_fragment)
        else:
            i += 1
    return fragments


def extractive_coverage_density(generated: str, source_text: str) -> Dict[str, float]:
    """Grusky et al. 2018 (Newsroom) coverage/density -- see module docstring.
    This is the citable, literature-anchored extractiveness measure for
    reporting results; use extractiveness_score() for the quality gate."""
    gen_tokens = _tokenize(generated)
    if not gen_tokens:
        return {"coverage": 0.0, "density": 0.0}
    src_tokens = _tokenize(source_text)
    fragments = _extractive_fragments(gen_tokens, src_tokens)
    n = len(gen_tokens)
    return {
        "coverage": sum(len(f) for f in fragments) / n,
        "density": sum(len(f) ** 2 for f in fragments) / n,
    }


def corpus_extractive_coverage_density(generated_texts: List[str], source_texts: List[str]) -> Dict[str, float]:
    if len(generated_texts) != len(source_texts):
        raise ValueError("generated_texts and source_texts must be the same length")
    if not generated_texts:
        return {"mean_coverage": 0.0, "mean_density": 0.0}
    results = [extractive_coverage_density(g, s) for g, s in zip(generated_texts, source_texts)]
    return {
        "mean_coverage": sum(r["coverage"] for r in results) / len(results),
        "mean_density": sum(r["density"] for r in results) / len(results),
    }
