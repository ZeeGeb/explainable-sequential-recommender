# Appendix Content: Matched Evidence-Count Experiment (recent_3 / recent_10 vs. IG)

Everything below is sourced directly from the actual pipeline (rendered prompts
pulled from `explanations_*.json`, config files as run, raw corpus-filtering
numbers already computed this session) — nothing here is reconstructed by
hand. Copy whichever sections are useful into the thesis appendix.

---

## A. Prompt Templates

The pipeline uses one shared template (`build_grounded_prompt_v2` in
`src/explain/prompts.py`) for both the attribution-guided condition
(`attribution_retrieval_v2`, "B"/"C") and the unguided conditions
(`retrieval_only_v2`, and the new `recent_3`/`recent_10` controls). Only two
things change between them: which items appear under USER EVIDENCE, and one
boolean flag (`guided`) that swaps a handful of words in the instructions —
critically, whether the evidence is described as "identified as influential
to the recommender's prediction" (guided=True) or "the user's raw recent
history, unfiltered" (guided=False). `recent_3`/`recent_10` always use
`guided=False`, even though the retrieval step itself is guided by the
recency-selected text — using the guided wording for recency-selected items
would be a false claim and would reintroduce a confound via prompt wording
alone.

Below are the **two real, unedited prompts** sent to GPT-4o-mini for the same
user and the same recommended item, differing only in the USER EVIDENCE
condition — the cleanest minimal pair in the dataset for illustrating the
manipulation.

### A.1 Guided condition (`attribution_retrieval_v2`)

User `AFNJHNMW2NCJC5NTYG35EEIPXU2Q`, recommended item `B0BWN7RXL4` (AHAVA Dead
Sea Water Mineral Foot Cream):

```
You are generating an explanation for a recommender system.

TASK
Explain why the recommended item was recommended to this specific user.

User id: AFNJHNMW2NCJC5NTYG35EEIPXU2Q

USER EVIDENCE (interactions identified as influential to the recommender's prediction for this user):
- AHAVA Time to Hydrate Essential Day Moisturizer.

RECOMMENDED ITEM
ID: B0BWN7RXL4
AHAVA Dead Sea Water Mineral Foot Cream.

TARGET EVIDENCE (further describes the recommended item):
- Evidence 1: title: AHAVA Dead Sea Water Mineral Foot Cream. metadata:  . review: Mine came as a thick cream, not a lotion. It's my cure-all for dry winter skin on the feet, elbows, knees, and elbows. It feels and smells amazing without being greasy. It almost feels like a treat when I use it, because it feels so luxurious.
- Evidence 2: title: AHAVA Dermud Intensive Foot Cream, For Dry Cracked Heels and Feet, Heals & Moisturizes Dry Skin, 3.4 fl.oz. metadata:  . review: I did not know what to expect when the product said that it had Dead Sea mud in the cream. Actually the color is a light golden color, it smells really nice (light almost floral fragrance), it goes on smoothly and it does soften my really hard and cracked skin on my heels of my feet. It is actuall
- Evidence 3: title: AHAVA Dead Sea Mineral Hand Cream, Travel Siz, 1.3 Fl Oz. metadata:  . review: The AHAVA Dead See Water Mineral Hand Cream does an excellent job at softening and moisturizing my hands. In fact, it's one of the best hand creams I've ever tried- and I've tried quite a few! I like that it absorbs quickly into my skin without leaving any greasy residue. Even better, the softness l
- Evidence 4: title: AHAVA Extreme Night Treatment, Night Moisturizer, Neck and Chest Cream to Smooth Skin and Reduce Wrinkles, 1 Fl Oz. metadata:  . review: I'm a big fan of this brand, which might explain why I was given it to review. I love their hand lotion and dead sea mud products as face/body masks. This is the first time I have tried a specific facial product from the brand that wasn't mud or mud related. This touts Dead Sea Osmoter, Dunaliella A
- Evidence 5: title: AHAVA Dead Sea Water Mineral Foot Cream. metadata:  . review: I've been using this for years. My feet love this cream. Not oily or sticky but moisturizes and relaxes very yummy!

RULES
1. Your explanation must focus on why this item is relevant to THIS USER, not merely why the item is good on its own.
2. Claims about the user's preferences or history must be supported ONLY by USER EVIDENCE.
3. USER EVIDENCE identifies historical interactions that influenced the recommendation. It does not automatically prove that the user likes or prefers those items or their attributes. Prefer factual wording such as 'your previous interaction with...' unless the USER EVIDENCE itself supports a stronger preference claim.
4. TARGET EVIDENCE may be used only to describe characteristics of the recommended item, never to infer what the user likes.
5. Do not infer that the user has a preference simply because reviewers of the recommended item liked a feature.
6. Connect at least one influential historical interaction to the recommended item when a supported relationship exists between them.
7. If no clear relationship exists between the influential history and the recommended item, do not invent one or infer a broader preference. State cautiously that the recommendation was influenced by the listed historical interactions, but that the available information does not support a more specific user-facing reason.
8. Do not copy sentences directly from the evidence, and do not quote review text verbatim.
9. Do not mention Integrated Gradients, evidence, reviews, retrieval, or other technical system details to the user.
10. Write 2 to 4 sentences. When a supported relationship exists, start with 'This item was recommended because'. When no clear relationship is supported, use cautious wording (per rule 7) instead of manufacturing a reason.
11. Do not repeat the same word, phrase, or item id more than once.
```

**Model output:**
> This item was recommended because your previous interaction with the AHAVA
> Time to Hydrate Essential Day Moisturizer suggests an interest in
> moisturizing products from the same brand. The recommended AHAVA Dead Sea
> Water Mineral Foot Cream is designed to provide hydration and relief for
> dry skin, similar to the benefits you may have appreciated in the
> moisturizer. While there isn't a direct indication of your specific
> preferences for foot care, this recommendation aligns with your engagement
> with AHAVA's moisturizing offerings.

### A.2 Unguided condition (`retrieval_only_v2`, same template reused by `recent_3`/`recent_10`)

Same user, same recommended item, same retrieval mechanism — only USER
EVIDENCE's label and the three rule sentences that reference it change:

```
You are generating an explanation for a recommender system.

TASK
Explain why the recommended item was recommended to this specific user.

User id: AFNJHNMW2NCJC5NTYG35EEIPXU2Q

USER EVIDENCE (the user's raw recent history, unfiltered, no relevance ranking):
- AHAVA Time to Hydrate Essential Day Moisturizer.

RECOMMENDED ITEM
ID: B0BWN7RXL4
AHAVA Dead Sea Water Mineral Foot Cream.

TARGET EVIDENCE (further describes the recommended item):
- Evidence 1: title: AHAVA Dead Sea Water Mineral Foot Cream. metadata:  . review: I've been using this for years. My feet love this cream. Not oily or sticky but moisturizes and relaxes very yummy!
- Evidence 2: title: AHAVA Dead Sea Water Mineral Foot Cream. metadata:  . review: Love love love this brand! I'm getting all of this collection. Feels great, smells even better.
- Evidence 3: title: AHAVA Dead Sea Water Mineral Foot Cream. metadata:  . review: Mine came as a thick cream, not a lotion. It's my cure-all for dry winter skin on the feet, elbows, knees, and elbows. It feels and smells amazing without being greasy. It almost feels like a treat when I use it, because it feels so luxurious.
- Evidence 4: title: AHAVA Dead Sea Mineral Hand Cream, Travel Siz, 1.3 Fl Oz. metadata:  . review: This is rich, smells good and feels great. The older I get the harder it seems to find hand cream that helps much with hands that have spent a lot of time in water and detergents and dealing with paper (which seems to wick the pulpit of the fingers). This small tube goes a long way. Now whether the
- Evidence 5: title: AHAVA Dead Sea Mineral Hand Cream, Travel Siz, 1.3 Fl Oz. metadata:  . review: Applies easily and non greasy. Works well for very dry hands.

RULES
1. Your explanation must focus on why this item is relevant to THIS USER, not merely why the item is good on its own.
2. Claims about the user's preferences or history must be supported ONLY by USER EVIDENCE.
3. USER EVIDENCE lists the user's raw recent history (no attribution guidance -- these are not claimed to be the specific interactions that influenced this recommendation). It does not automatically prove that the user likes or prefers those items or their attributes. Prefer factual wording such as 'your previous interaction with...' unless the USER EVIDENCE itself supports a stronger preference claim.
4. TARGET EVIDENCE may be used only to describe characteristics of the recommended item, never to infer what the user likes.
5. Do not infer that the user has a preference simply because reviewers of the recommended item liked a feature.
6. Connect at least one historical interaction to the recommended item when a supported relationship exists between them.
7. If no clear relationship exists between the user's history and the recommended item, do not invent one or infer a broader preference. State cautiously that the recommendation draws on the user's listed recent history, but that the available information does not support a more specific user-facing reason.
8. Do not copy sentences directly from the evidence, and do not quote review text verbatim.
9. Do not mention Integrated Gradients, evidence, reviews, retrieval, or other technical system details to the user.
10. Write 2 to 4 sentences. When a supported relationship exists, start with 'This item was recommended because'. When no clear relationship is supported, use cautious wording (per rule 7) instead of manufacturing a reason.
11. Do not repeat the same word, phrase, or item id more than once.
```

**Model output:**
> This item was recommended because your previous interaction with the AHAVA
> Time to Hydrate Essential Day Moisturizer suggests an interest in skincare
> products from the same brand. The recommended foot cream is also part of
> the AHAVA line, which may align with your preferences for moisturizing and
> nourishing products. While there isn't a direct link to foot care in your
> history, the recommendation draws on your engagement with AHAVA's
> offerings, indicating a potential fit for your skincare routine.

*(Note: for `recent_3`/`recent_10` specifically, USER EVIDENCE is populated
with the 3 or 10 most-recent raw history items respectively, and TARGET
EVIDENCE retrieval is additionally guided by a query built from that
recency-selected text — `history_query=recent_N_query` — rather than
`history_query=None` as in plain `retrieval_only_v2`. The prompt *shape* is
identical to the example above; only which items populate USER EVIDENCE and
which documents get retrieved for TARGET EVIDENCE differ.)*

---

## B. Audit Examples (claim-level classification rubric, illustrated)

All human auditing in this experiment used a **four-class, claim-text-only**
rubric — the classification depends only on what the claim sentence itself
asserts, not on what the user's full history happens to contain. A full,
untruncated `historical_items_full` string was consulted only to verify
whether a specific named entity in the claim text actually appears in that
user's real history (not to search for alternative entities the claim didn't
name).

| Class | Definition |
|---|---|
| `explicit_unique_historical_reference` | The claim text itself names a specific, real, verifiable historical item/business — not a category, not a brand alone. |
| `brand_level_not_unique_item` | The claim names a brand (e.g. "SheaMoisture") but not a specific unique item within it. |
| `generic_or_category_reference` | The claim names a category or attribute (cuisine type, venue type, "casual atmosphere," "outdoor seating," "good for groups") rather than a specific item. |
| `not_identifiable` | The claim is vague, with no specific or category-level reference at all (e.g. "your previous interactions," "past preferences"). |

Six real examples from the Yelp audit (`attribution_retrieval_top10_v2` /
"C" arm), spanning all four classes plus one deliberately tricky case:

**1. Explicit — single named business**
> Claim: *"This item was recommended because your previous interaction with
> Royal India suggests an interest in Indian cuisine."*
> Target: Haveli Indian Cuisine & Bar
> History (abridged): Lithia Reno Subaru; 1, 2, Tea; **Royal India**
> [Indian, Restaurants]; Skyline Kitchen & Vine
> → `explicit_unique_historical_reference` — "Royal India" is named directly
> in the claim text and is verified present in the user's real history.

**2. Explicit — two named businesses (the most common Yelp survivor pattern)**
> Claim: *"The user's previous interactions with places like Fat Dan's Deli
> and Super Tortas indicate why Goose The Market was recommended."*
> Target: Goose The Market
> History (abridged): Riviera Maya Mexican Restaurant; ...; **Super
> Tortas** [Mexican, Restaurants, Sandwiches]; **Fat Dan's Deli** [Delis,
> Burgers, ...]
> → `explicit_unique_historical_reference` — both named businesses verified
> present. This two-business-name pattern (not seen on Beauty) accounts for
> roughly half of Yelp's explicit survivors.

**3. Generic/category reference**
> Claim: *"The presence of outdoor seating and a full bar may appeal to your
> preferences."*
> Target: Bundox Bocce
> → `generic_or_category_reference` — "outdoor seating" and "full bar" are
> Yelp business attributes, not references to a specific historical item.

**4. Not identifiable**
> Claim: *"The recommendation is influenced by your historical
> interactions."*
> Target: Havana Harry's
> → `not_identifiable` — no specific item, brand, or even category is named;
> this hedge phrasing is the single most common claim pattern across every
> arm in both datasets.

**5. Brand-level, not a unique item** (from the Beauty `recent_3` audit)
> Claim: *"The recommendation draws on your history with SheaMoisture."*
> Target: SheaMoisture Detox Shea Butter Bath Soap for Sensitive Skin
> → `brand_level_not_unique_item` — names a brand the user has bought from
> before, but not a specific prior item.

**6. Self-match trap — correctly classified `not_identifiable` despite a
literal name match in history**
> Claim: *"The recommended item shares the same attributes as those you have
> previously interacted with."*
> Target: ShopRite of Cheltenham
> History: Treesy's Soul Food Cafe; **ShopRite of Cheltenham** [...];
> ShopRite of Cheltenham [...]; ShopRite of Cheltenham [...]
> → `not_identifiable`. Although "ShopRite of Cheltenham" literally appears
> in this user's history, the CLAIM TEXT never names it or any other
> specific item — it only says "those you have previously interacted with."
> The rubric is claim-text-only: a coincidental overlap between the target
> and its own retrieved candidate pool does not retroactively make a vague
> claim specific. This exact artifact (target item leaking into its own
> candidate pool) was the single largest source of false positives in the
> automated lexical resolver used elsewhere in this experiment as a loose
> proxy, which is precisely why the human audit could not be skipped.

---

## C. Evaluation Protocol

### C.1 Claim extraction and Rule-7 rejudging
Explanations are first decomposed into individual claims by an automated
extractor; each claim is independently judged for semantic groundedness
against the retrieved evidence ("Rule 7" judging). Only claims of type
`causal_connection` (claims asserting a reason tied to the user's history,
as opposed to claims purely describing the target item) are in scope for the
traceability analysis below — this filter is applied identically whether
the downstream judgment is automated (resolver) or manual (human audit).

### C.2 Human audit procedure
For each arm under audit: claims were batch-dumped (40 claims/batch) with
claim text, target item title, and a compacted rendering of the full
(untruncated) historical-items string, then classified one-by-one by hand
against the four-class rubric in Section B. A full-history string search was
performed whenever a claim named something not visible in a truncated
preview, to avoid false `not_identifiable` verdicts caused only by
truncation. Negation and self-match artifacts (Section B, example 6) were
checked explicitly before confirming any `explicit` verdict.

### C.3 Automated lexical-anchor resolver (used only as an explicitly-labeled proxy)
An automated resolver attempts to match a claim's text against candidate
historical item titles via lexical-anchor matching (`was_auto_resolved`).
Its precision was independently measured against human labels at 24–68%
depending on arm/dataset, with two recurring failure modes: (a)
**self-match artifacts** — the target item or an unrelated entity leaking
into its own retrieved candidate pool (Section B, example 6); (b) **generic
lexical overlap** — vague claims matching an unrelated item via a shared
common word. Because of this known imprecision, the resolver's output is
used in this experiment **only** as an explicitly-labeled "loose proxy" for
arms that were never hand-audited under a loose rubric (Beauty's
`recent_3`/`recent_10`) — it is never substituted for a human label where
one exists, and every table using it is labeled as automated, not
human-validated.

### C.4 Statistical comparison (paired, per-user)
Per-user traceability is defined as: does this (user, arm) have **at least
one** `explicit_unique_historical_reference` claim? A user with zero
extracted `causal_connection` claims in an arm is treated as untraceable
(False) for that arm — a genuine negative (nothing to resolve), not missing
data. Two arms are compared over the full union of users with at least one
qualifying claim in *either* arm, via:
- **McNemar's exact test** on the 2×2 (both / neither / A-only / B-only)
  contingency table, and
- **Paired bootstrap** (10,000 resamples) on the difference in traceability
  rate, reporting a 95% CI.

This machinery (`experiment4_traceability_paired_test.py`,
`ig_reference_alignment.py`'s `mcnemar_coverage`/
`bootstrap_paired_coverage_diff`) is shared, unmodified statistical code
reused from the thesis's original Experiment 4 and Experiment 2 analyses;
only the two arm names being compared are parameterized.

### C.5 Same-population guarantee
All variants for a given dataset are generated from an **identical** sample
of 100 users: `src/generate_explanations.py` draws `random.Random(42)
.sample(eligible_users, 100)` from a dataset-derived list that depends only
on the (shared, unchanged) processed CSV and split code — not on which
explanation variant is being run. This was verified empirically for Beauty:
the union of users appearing in any of the four arms' `causal_connection`
claims is exactly 100, all contained within the single 100-user population,
and the (recommended item, user) pairing matches across arms wherever
checked (apparent text mismatches traced to character-encoding artifacts
between separate CSV exports, not different recommendations).

---

## D. Experiment Configurations

Four new configs were added, each a minimal variant of an existing
dataset/model config — same SASRec checkpoint, same evidence index, same
generation hyperparameters; only `explanation.variants` and
`paths.results_dir` differ:

| Config | Dataset | Variant | Matches evidence count of |
|---|---|---|---|
| `configs/beauty_dev_openai_recent3.yaml` | Beauty | `recent_3` | `attribution_retrieval_v2` (IG top-3) |
| `configs/beauty_dev_openai_recent10.yaml` | Beauty | `recent_10` | `attribution_retrieval_v2_top10` (IG top-10) |
| `configs/yelp_dev_openai_recent3.yaml` | Yelp | `recent_3` | `attribution_retrieval_v2` (IG top-3) |
| `configs/yelp_dev_openai_recent10.yaml` | Yelp | `recent_10` | `attribution_retrieval_v2_top10` (IG top-10) |

Shared hyperparameters across all four (and their IG-selection counterparts):

```yaml
model:
  seq_len: 50
  emb_dim: 128
  n_heads: 4
  n_layers: 2
  dropout: 0.2
  backbone: sasrec

training:
  batch_size: 128
  lr: 0.001
  epochs: 10
  num_neg: 1
  weight_decay: 0.0
  mask_prob: 0.2
  seeds: [42]

explanation:
  retriever_model: sentence-transformers/all-MiniLM-L6-v2
  generator_backend: openai
  generator_model: gpt-4o-mini
  ig_steps: 32
  top_m_influential: 3
  retrieval_topk: 5
  retrieval_weights:
    target_sim: 0.5
    history_sim: 0.35
    quality: 0.15
  num_eval_users: 100
  quality_gate_enabled: true
  quality_gate_extractiveness_threshold: 0.5
  quality_gate_retry_repetition_penalty: 1.8

preprocessing:
  min_user_interactions: 5
  min_item_interactions: 5
  max_seq_len: 50
  review_snippet_chars: 300
```

Dataset-specific paths (Beauty):
```yaml
dataset:
  processed_csv: data/processed/amazon_beauty_small.csv
  evidence_dir: data/indices/amazon_beauty_dev
paths:
  checkpoint_dir: results/amazon_beauty_dev/checkpoints
```

Dataset-specific paths (Yelp):
```yaml
dataset:
  processed_csv: data/processed/yelp_small.csv
  evidence_dir: data/indices/yelp
paths:
  checkpoint_dir: results/yelp_dev/checkpoints
```

Generation commands actually run:
```
python -m src.generate_explanations --config configs/beauty_dev_openai_recent3.yaml
python -m src.generate_explanations --config configs/beauty_dev_openai_recent10.yaml
python -m src.generate_explanations --config configs/yelp_dev_openai_recent3.yaml
python -m src.generate_explanations --config configs/yelp_dev_openai_recent10.yaml
```
400 new GPT-4o-mini calls total (100 users × 4 configs), 0 failures on
retry-exhausted runs (3 transient Yelp `recent_10` failures from an
OpenAI billing lapse were successfully re-run to completion: full 400/400
final coverage).

---

## E. Data Filtering Statistics (5-core filtering, source corpus vs. final sample)

Computed by streaming the raw review files and repeatedly counting
qualifying (user, item) pairs until convergence (9 passes for both
datasets), *before* any subsampling — i.e. this reflects the full available
corpus, not just the ~45–48k-user sample actually used for training.

| Measure | Beauty Source | Beauty Five-core | Yelp Source | Yelp Five-core |
|---|---|---|---|---|
| Interactions | 23,911,390 | 6,860,059 | 5,949,265 | 3,455,169 |
| Distinct users | 11,325,787 | 750,834 | 1,797,892 | 234,496 |
| Distinct items | 1,028,731 | 211,451 | 133,380 | 94,189 |
| Retained fraction (interactions) | — | 28.69% | — | 58.08% |
| Retained fraction (users) | — | 6.63% | — | 13.04% |
| Retained fraction (items) | — | 20.55% | — | 70.63% |

Final sampled/processed datasets actually used for all training and
generation in this experiment (subsampled from the five-core-qualifying
population, not the raw source):

| Measure | Beauty (`amazon_beauty_small.csv`) | Yelp (`yelp_small.csv`) |
|---|---|---|
| Rows (interactions) | 338,584 | 663,267 |
| Distinct users | 47,823 | 45,983 |
| Distinct items | 39,722 | 35,925 |
| Mean interactions/user | ~7.1 | ~14.4 |

Yelp retains a much larger share of its raw corpus under 5-core filtering
across every dimension — attributable to its repeat-visit consumption
pattern (users re-reviewing the same restaurants), a well-documented
property of POI/business-review data not present in Amazon's largely
non-repeating purchase pattern. This same density difference is why Yelp's
`recent_3`/`recent_10`/C/B human audits could draw on richer per-user
history (avg. ~14.4 interactions) than Beauty's (avg. ~7.1).
