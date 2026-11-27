# Attribution-Guided, Retrieval-Augmented Explanations for Sequential Recommendation

Implementation for the thesis methodology: a SASRec sequential recommender,
an Integrated-Gradients attribution stage, a FAISS + Sentence-Transformers
evidence retriever, and a FLAN-T5/GPT-2/GPT-4o-mini explanation generator,
evaluated for ranking accuracy, explanation quality, groundedness,
counterfactual faithfulness, and claim-level semantic traceability. Runs on
two datasets, Amazon Beauty and Yelp.

## Repository structure

```
thesis_xrec/
  configs/            per-dataset/generator/ablation-variant configs -- see
                      "Run the experiment suite" below for which to use when
  docs/
    evaluation_methodology.md       claim-level evaluation protocol (rubric,
                                     statistical tests, known limitations)
    annotation_policy.md            human-audit classification policy
    semantic_eval_analysis_plan.md  Experiment 4 analysis plan
  data/
    raw/              downloaded/extracted source files (gitignored)
    processed/        core-filtered CSVs produced by preprocess_*.py / subsample.py
    indices/          FAISS indices + evidence passages produced by build_evidence.py
  src/
    data/
      download.py         Amazon Reviews 2023 auto-download; Yelp manual instructions
      preprocess_amazon.py Amazon raw jsonl.gz -> processed CSV, 5-core filtered
      preprocess_yelp.py   Yelp raw json -> processed CSV, 5-core filtered (memory-
                            bounded multi-phase pipeline; supports --max_users sampling)
      subsample.py         downsamples an already-processed CSV without re-streaming raw files
      validate_processed.py empirical data-quality audit for a processed CSV
      sequence.py          shared vocab/sequence/split/dataset utilities
      build_evidence.py    builds the evidence store + FAISS index (chunked, memory-bounded)
    models/
      sasrec.py            SASRec, BERT4Rec, PopularityRecommender
    explain/
      attribution.py       Integrated Gradients + heuristic ablation baselines
      retrieval.py          attribution-guided vs. unguided evidence retrieval
      prompts.py           prompt templates for each ablation variant
      generator.py          FLAN-T5 wrapper
      openai_generator.py   GPT-4o-mini wrapper (same prompts/quality gate/metrics as FLAN-T5)
      gpt2_generator.py     raw GPT-2 wrapper (weak, non-instruction-tuned data point)
      quality_gate.py       post-generation copy/leak detection + one deterministic retry
    eval/
      ranking.py           Recall/NDCG/MRR/HitRate@k
      text_metrics.py      BLEU, ROUGE-L, BERTScore
      groundedness.py      lexical-overlap groundedness / unsupported-claim rate
      extractiveness.py    verbatim-copying diagnostics (gate-facing + literature-anchored)
      personalization.py   unsupported user-preference rate
      faithfulness.py      counterfactual score-drop + attribution-citation overlap
      counterfactual_masking.py  Experiment 3: IG attribution vs. SASRec score, deletion/masking
      ig_attribution_audit.py    Experiment 1: numerical validation of the IG pipeline itself
      stats.py             Wilcoxon, Friedman+Holm, bootstrap CI
      semantic/            Experiment 4: claim-level extraction, LLM-judge entailment,
                            human-audit tooling, and paired statistical comparisons --
                            see docs/evaluation_methodology.md for the full protocol
    train.py                trains a backbone across seeds, saves checkpoint + metrics
    generate_explanations.py runs the attribution -> retrieval -> generation pipeline
    run_experiments.py      orchestrates the full suite end to end
  notebooks/
    run_experiment.ipynb    interactive runner + result analysis/plots
  results/                  metrics json, explanation samples, plots (gitignored)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10 or 3.11 and a CUDA GPU are recommended (SASRec/BERT4Rec training
and FLAN-T5 generation both run on CPU too, just slower). `bert-score` and
FLAN-T5 will download model checkpoints from the Hugging Face Hub on first use.
GPT-4o-mini needs `OPENAI_API_KEY` set in the shell (never hardcoded in a
config or source file); GPT-2 needs no API key, just `transformers`.

`datasets` is intentionally pinned to `2.21.0`: `McAuley-Lab/Amazon-Reviews-2023`
is a script-based Hugging Face dataset repo, and `datasets>=4.0` removed script
execution entirely (you'll see `RuntimeError: Dataset scripts are no longer
supported` on a newer version). If you ever `pip install -U datasets`, downgrade
it back with `pip install datasets==2.21.0` before running `src/data/download.py`.

## 1. Get the data

### Amazon Reviews 2023 — Beauty and Personal Care

Downloaded automatically from the Hugging Face Hub (`McAuley-Lab/Amazon-Reviews-2023`):

```bash
python -m src.data.download amazon --category Beauty_and_Personal_Care \
    --out_dir data/raw/amazon_beauty

# optional: cap the number of reviews for a fast first pass, e.g. 200k rows
python -m src.data.download amazon --category Beauty_and_Personal_Care \
    --out_dir data/raw/amazon_beauty --max_rows 200000

python -m src.data.preprocess_amazon \
    data/raw/amazon_beauty/reviews.jsonl.gz \
    data/raw/amazon_beauty/meta.jsonl.gz \
    data/processed/amazon_beauty.csv
```

Optionally downsample a processed CSV to a smaller, still-valid dataset
without re-streaming the raw files (`src/data/subsample.py`):

```bash
python -m src.data.subsample data/processed/amazon_beauty.csv \
    data/processed/amazon_beauty_small.csv --n_users 50000 --min_interactions 3
```

### Yelp Open Dataset

Yelp requires accepting a terms-of-use form on their site, so the download
cannot be scripted. Run this for the exact manual steps:

```bash
python -m src.data.download yelp-instructions
```

In short: download the archive from https://www.yelp.com/dataset, extract
`yelp_academic_dataset_review.json` and `yelp_academic_dataset_business.json`
into `data/raw/yelp/`, then:

```bash
python -m src.data.preprocess_yelp \
    data/raw/yelp/yelp_academic_dataset_review.json \
    data/raw/yelp/yelp_academic_dataset_business.json \
    data/processed/yelp_small.csv \
    --max_users 50000 --seed 42
```

`preprocess_yelp.py` finds the full 5-core-qualifying user/item population
first, then samples `--max_users` from that qualifying pool (not from the
raw population, where random sampling collapses under 5-core re-filtering)
before materializing review text only for the sampled users. Omit
`--max_users` to keep the entire qualifying population.

Both preprocessing scripts apply iterative 5-core filtering and sort each
user's interactions chronologically, matching the split protocol in the
methodology chapter. `src/data/validate_processed.py` runs an empirical
data-quality audit (list-repr artifacts, mojibake, phrase repetition) on
any processed CSV.

## 2. Build the evidence store

```bash
python -m src.data.build_evidence data/processed/amazon_beauty.csv data/indices/amazon_beauty
```

This embeds one compact passage per interaction (item title + metadata + a
review snippet) with `sentence-transformers/all-MiniLM-L6-v2` and writes a
FAISS index, processed in memory-bounded chunks. If you skip this step,
`generate_explanations.py` builds the same index in-memory on the fly
(slower, but nothing breaks).

## 3. Run the experiment suite

```bash
# everything: ranking comparison across backbones, explanation ablation, significance tests
python -m src.run_experiments --config configs/beauty.yaml

# just train one backbone
python -m src.train --config configs/beauty.yaml --backbone sasrec

# just the explanation pipeline (requires a trained SASRec checkpoint)
python -m src.generate_explanations --config configs/beauty.yaml
```

`configs/` holds one file per dataset/generator-backend/ablation-variant
combination actually run for the thesis (e.g. `beauty_dev_openai_v2.yaml`
for GPT-4o-mini with the v2 prompt and IG top-3 selection,
`beauty_dev_openai_v2_top10.yaml` for the IG top-10 evidence-count ablation,
`beauty_dev_openai_recent3.yaml`/`recent10.yaml` for the recency-selection
matched-evidence-count controls, and Yelp companions of each). Every config
sets `explanation.generator_backend` (`flan`, `openai`, or `gpt2`) and
`explanation.variants` (which prompt/evidence-selection condition(s) to
run); see `src/generate_explanations.py`'s `get_generator()`/`build_prompt()`
for the full dispatch logic.

Or drive the whole thing interactively from **`notebooks/run_experiment.ipynb`**,
which also renders the ranking, groundedness, faithfulness, and ablation
comparisons as plots.

## 4. Claim-level semantic evaluation (Experiment 4)

Beyond the lexical groundedness proxy, `src/eval/semantic/` runs an
LLM-judge pipeline over individually extracted claims: extraction
(`claim_extraction.py`), provenance-aware entailment judging against both
the user's true history and only what the saved prompt actually showed
(`evidence_registry.py`, `entailment_judge.py`), and paired statistical
comparisons across ablation arms (`paired_statistical_comparison.py`,
`experiment4_traceability_paired_test.py`). A lexical-anchor resolver gives
a fast automated traceability estimate; its precision against human labels
is independently validated, not assumed (`ig_reference_alignment.py`).

```bash
python -m src.eval.semantic.run_claim_evaluation \
    --config configs/beauty_dev_openai_v2.yaml \
    --output results/semantic_eval/claims.jsonl \
    --workers 8
```

See `docs/evaluation_methodology.md` for the full claim-classification
rubric, the human-audit procedure, and the statistical test methodology;
`docs/annotation_policy.md` for the human-audit classification policy.

## What gets produced

Under `results/<dataset_name>/`:
- `ranking_<backbone>.json` — per-seed and mean/std Recall@10, NDCG@10, MRR@10, HitRate@10
- `explanations_<variant>.json` — sampled prompts, generations, and per-sample metrics for each ablation variant
- `explanation_summary.json` — corpus-level groundedness / hallucination / BLEU / ROUGE-L / BERTScore per variant
- `faithfulness_counterfactual.json` — per-user counterfactual score-drop results
- `final_report.json` — everything above consolidated, plus significance test results

Under `results/semantic_eval/` and `results/ig_audit/` — claim-level outputs
from the Experiment 4 pipeline (judged claims, resolver/alignment reports,
paired statistical comparisons); see `docs/evaluation_methodology.md`.

## SASRec: provenance and adaptations

Per the thesis's scope statement ("the recommendation component is centred
on SASRec... [it] is not itself a novel contribution"), `SASRec` in
[src/models/sasrec.py](src/models/sasrec.py) is a **faithful port**, not an
original implementation. The source is
[pmixer/SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch)
(Apache-2.0) — the PyTorch implementation the original paper authors' own
repository ([kang205/SASRec](https://github.com/kang205/SASRec)) links to as
"the" PyTorch port of their TensorFlow original (Kang & McAuley, ICDM 2018).

**Ported faithfully** (model, training data construction, evaluation protocol):
- No `key_padding_mask`. Padding is handled purely via `padding_idx=0` on
  both the item and position embedding tables, so padding positions
  contribute zero vectors to attention rather than being hard-excluded.
- Item embeddings scaled by `sqrt(emb_dim)`; position ids run `1..seq_len`
  and are zeroed at padding steps.
- Post-norm transformer block ordering (attention → residual → LayerNorm →
  feed-forward → residual → LayerNorm), the reference's default configuration.
- Conv1d-based (`kernel_size=1`) position-wise feed-forward network.
- Xavier-normal initialization on every parameter, with the padding rows of
  both embedding tables explicitly re-zeroed afterward.
- Whole-sequence teacher-forcing training: one `(seq, pos, neg)` triple per
  user covering the entire padded sequence, predicting item *t+1* from item
  *t* at every valid position in a single forward pass — not one truncated
  prefix per training example.
- Negative sampling excludes a user's *entire* interaction history, not just
  the current step's target.
- `BCEWithLogitsLoss`, computed only at non-padding target positions; Adam
  with `betas=(0.9, 0.98)`.
- Evaluation ranks the true next item against 100 randomly-sampled negatives
  (`src/eval/ranking.py`'s `evaluate_sasrec_sampled`), matching the original
  paper's reported metric — not a full-catalog ranking.

**Deliberately adapted** (documented here and in code comments at each site):
- Their raw `user item` `.txt`-file loading (`data_partition`/`build_index`)
  → this project's processed-CSV pipeline (`src/data/sequence.py`), since
  the explanation stage needs review/metadata columns their format has no
  concept of.
- Their multiprocessing `WarpSampler` (background worker processes feeding a
  queue) → a standard `torch.utils.data.DataLoader` over
  `SASRecPaperDataset`. Same per-user sampling logic; removes multiprocessing
  fragility on a memory-constrained instance.
- `nn.MultiheadAttention(batch_first=True)` used directly, replacing their
  manual pre/post `transpose(0, 1)` calls around a seq-first attention call.
  Mathematically identical — a newer-PyTorch-API choice, not a behavioral one.
- `score_items()` / `full_sort_scores()` are added as thin compatibility
  methods (built on the same `log2feats` machinery as the ported
  `forward`/`predict`) so this project's attribution (`src/explain/attribution.py`)
  and counterfactual-faithfulness (`src/eval/faithfulness.py`) modules, which
  need a score for one or a few explicit candidate items, can call SASRec
  the same way they call the other backbones. Not part of the reference API.

**Not ported / out of current scope:** BERT4Rec and the popularity baseline
remain in `src/models/sasrec.py` unchanged and share no code with the SASRec
port above. Per the thesis's scope statement they are optional recommendation
baselines ("where implemented"), not a requirement — the current experimental
design centers on SASRec alone.

## Notes on scope

- Groundedness/hallucination are measured two ways: a fast lexical
  content-overlap heuristic (`src/eval/groundedness.py`), and the slower
  claim-level LLM-judge pipeline (`src/eval/semantic/`) that provides the
  thesis's primary traceability evidence. Treat the lexical proxy as a
  first-pass automatic signal, not a substitute for the claim-level audit.
- BLEU/ROUGE/BERTScore use each user's own review of the target item as the
  reference explanation (the standard "review-as-explanation" convention
  from PETER/ERRA-style evaluation).
- PETER / ERRA / XRec are not vendored here as baselines; the `explanation.variants`
  in the configs (`raw_history`, `retrieval_only`, `attribution_retrieval`, and
  their v2/ablation variants) are the ablation baselines that isolate your own
  contribution. Cloning and running the published PETER/ERRA/XRec repos as
  external baselines is a separate step.
