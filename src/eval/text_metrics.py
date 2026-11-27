# file: src/eval/text_metrics.py
"""
Surface-level and semantic text-generation metrics (methodology Sec 3.8.2,
"Evaluation metrics"). BLEU/ROUGE-L are reported only for continuity with
older explainable-recommendation work (PETER, ERRA); they are treated as
secondary evidence, since n-gram overlap does not establish faithfulness.
BERTScore is used as the primary semantic-adequacy metric. BERTScore
downloads a BERT checkpoint on first use and is optional: if `bert-score`
is not installed, `compute_bertscore` returns None fields rather than failing
the whole evaluation run.

BLEURT, also named in Sec 3.8.2 as a complementary semantic-quality metric,
is deliberately NOT implemented here. BLEURT requires its own separately
downloaded, fine-tuned checkpoint and has known cross-version fragility
comparable to the BERTScore/transformers incompatibility already hit once in
this project (see compute_bertscore's except clause below) -- adding a
second such dependency for marginal additional coverage over BERTScore
(both are learned, embedding-based semantic-adequacy metrics) was judged not
worth the added fragility risk given the project's remaining time budget.
This is a deliberate scope decision, not an oversight: the methodology text
should be revised to state this exclusion and its reasoning explicitly,
rather than leaving BLEURT as a promised-but-silently-unused metric.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from rouge_score import rouge_scorer
import sacrebleu


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    refs = [[r] for r in references]
    bleu = sacrebleu.corpus_bleu(predictions, list(zip(*refs)))
    return float(bleu.score)


def compute_rouge_l(predictions: List[str], references: List[str]) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(predictions, references)]
    return float(sum(scores) / len(scores)) if scores else 0.0


def compute_bertscore(predictions: List[str], references: List[str], lang: str = "en") -> Optional[Dict[str, float]]:
    try:
        from bert_score import score as bert_score
        P, R, F1 = bert_score(predictions, references, lang=lang, verbose=False)
        return {
            "bertscore_precision": float(P.mean()),
            "bertscore_recall": float(R.mean()),
            "bertscore_f1": float(F1.mean()),
        }
    except ImportError:
        return None
    except Exception as e:
        # bert-score's underlying tokenizer call has known incompatibilities
        # with some transformers versions (e.g. RobertaTokenizer missing
        # build_inputs_with_special_tokens on certain version combinations).
        # This computation runs at the very end of a potentially long-running
        # generation pass -- BLEU/ROUGE/groundedness/faithfulness are already
        # computed and saved by this point, so a broken BERTScore dependency
        # should degrade this one optional metric, not crash the whole run
        # and lose everything after it.
        print(f"WARNING: BERTScore computation failed ({type(e).__name__}: {e}); skipping it for this run.")
        return None


def compute_text_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references must be the same length")
    if not predictions:
        return {}

    metrics = {
        "BLEU": compute_bleu(predictions, references),
        "ROUGE-L": compute_rouge_l(predictions, references),
    }
    bert = compute_bertscore(predictions, references)
    if bert is not None:
        metrics.update(bert)
    return metrics
