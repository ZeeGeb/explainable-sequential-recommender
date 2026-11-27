# file: src/explain/prompts.py
"""
Prompt construction for the four explanation variants compared in the
ablation study (see methodology, "Ablation studies" and "Prompt engineering
strategy"):

  - raw_history:         no retrieval, no attribution. The prompt only lists
                          the user's raw recent history and asks the model to
                          explain the recommendation from that alone. This is
                          the "unconstrained free-form prompting" baseline
                          that the thesis argues is prone to hallucination.
  - retrieval_only:      retrieval-augmented, but evidence is retrieved using
                          only the target item (no attribution guidance).
  - attribution_retrieval: the full proposed method. Evidence is retrieved
                          using both the target item and the attribution-
                          identified influential history, and the prompt
                          explicitly names those influential items.
  - attribution_retrieval_v2: same evidence (unchanged retrieval), but the
                          prompt structurally separates USER EVIDENCE (the
                          influential history's own text) from TARGET
                          EVIDENCE (retrieved target-item reviews) and bars
                          the generator from inferring a user preference
                          from target-item reviews alone -- see
                          build_grounded_prompt_v2 and
                          src/eval/personalization.py for the failure mode
                          this responds to.
  - retrieval_only_v2:    same fix, applied to retrieval_only. v1's
                          retrieval_only prompt has the identical structural
                          flaw as v1's attribution_retrieval (bare history
                          item ids, one undifferentiated evidence list) --
                          it just isn't attribution-guided. USER EVIDENCE
                          here is the user's raw history text (not
                          IG-selected, since this variant has no attribution
                          guidance by design) instead of influential-item
                          text; TARGET EVIDENCE is the same target-only
                          retrieval as v1. Exists so that comparing
                          retrieval_only against attribution_retrieval_v2
                          isn't confounded by one side having the old flaw
                          and the other not.

All grounded variants share the same instruction block: explain in
user-facing language, ground every claim in the supplied evidence, and avoid
unsupported claims. Only the evidence source and framing differ, which is
what makes the ablation a controlled comparison rather than a confound
between "better prompt" and "better evidence".

No few-shot example is included: FLAN-T5 tends to recite a fixed example's
wording almost verbatim regardless of the real recommended item, which is
worse than the instructions-only baseline's verbatim-copying-from-evidence
failure mode (tracked via src/eval/extractiveness.py) since the recited
content is unrelated to the real item rather than merely unparaphrased.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


GROUNDING_INSTRUCTIONS = (
    "Write a short explanation of 2 to 4 sentences for why this item was recommended.\n"
    "Start the explanation with 'This item was recommended because' and then give the reason.\n"
    "Paraphrase the evidence in your own words. Do not copy sentences directly from the "
    "evidence, and do not quote review text verbatim.\n"
    "Only use reasons supported by the evidence provided above.\n"
    "Do not invent facts, attributes, or user preferences that are not in the evidence.\n"
    "Explain how the recommendation connects to the user's historical preferences.\n"
    "Do not repeat the same word, phrase, or item id more than once."
)


def build_prompt_raw_history(
    user_id: str,
    target_item_id: str,
    target_item_text: str,
    raw_history_texts: List[str],
    extra_instruction: str = "",
) -> str:
    history_str = "\n".join(f"- {t}" for t in raw_history_texts) if raw_history_texts else "- (no history available)"
    prompt = f"""
You are generating an explanation for a recommender system.

User id: {user_id}
Recommended item: {target_item_id} ({target_item_text})

User's raw recent history (unfiltered, no relevance ranking):
{history_str}

Write a short explanation of 2 to 4 sentences for why this item was recommended,
based only on the history above.
Start the explanation with 'This item was recommended because' and then give the reason.
Paraphrase the history in your own words. Do not copy text directly from the history above.
Do not invent facts that are not listed.
Do not repeat the same word, phrase, or item id more than once.
{extra_instruction}
"""
    return prompt.strip()


def build_grounded_prompt(
    user_id: str,
    target_item_id: str,
    history_item_ids: List[str],
    evidence_docs: List[Dict],
    guided: bool,
    extra_instruction: str = "",
) -> str:
    evidence_str = "\n".join(f"- Evidence {i + 1}: {d['text']}" for i, d in enumerate(evidence_docs))
    if not evidence_str:
        evidence_str = "- (no evidence retrieved)"
    history_str = ", ".join(map(str, history_item_ids)) if history_item_ids else "(none identified)"
    history_label = "Most influential past item ids (attribution-identified)" if guided else "Recent past item ids"

    prompt = f"""
You are generating an explanation for a recommender system.

User id: {user_id}
Recommended item id: {target_item_id}
{history_label}: {history_str}

Supporting evidence:
{evidence_str}

{GROUNDING_INSTRUCTIONS}
{extra_instruction}
"""
    return prompt.strip()


def _grounding_instructions_v2(guided: bool) -> str:
    """Rules 3, 6, and 7 reference "influential" history / "influenced the
    recommendation" -- language that's only accurate when USER EVIDENCE
    actually is the IG-selected influential subset (attribution_retrieval_v2,
    guided=True). For retrieval_only_v2 (guided=False), USER EVIDENCE is the
    user's raw recent history with no attribution guidance at all, so
    claiming it was "identified as influential" or "influenced the
    recommendation" would overstate what that variant's evidence actually
    represents -- a different kind of unsupported claim than the one this
    prompt exists to prevent, just planted by the prompt itself instead of
    the generator.
    """
    if guided:
        user_evidence_desc = "identifies historical interactions that influenced the recommendation"
        connect_phrase = "Connect at least one influential historical interaction"
        relationship_phrase = "between the influential history and the recommended item"
        abstain_phrase = "the recommendation was influenced by the listed historical interactions"
    else:
        user_evidence_desc = "lists the user's raw recent history (no attribution guidance -- these are not claimed to be the specific interactions that influenced this recommendation)"
        connect_phrase = "Connect at least one historical interaction"
        relationship_phrase = "between the user's history and the recommended item"
        abstain_phrase = "the recommendation draws on the user's listed recent history"

    return (
        "1. Your explanation must focus on why this item is relevant to THIS USER, not merely "
        "why the item is good on its own.\n"
        "2. Claims about the user's preferences or history must be supported ONLY by USER EVIDENCE.\n"
        f"3. USER EVIDENCE {user_evidence_desc}. It "
        "does not automatically prove that the user likes or prefers those items or their attributes. "
        "Prefer factual wording such as 'your previous interaction with...' unless the USER EVIDENCE "
        "itself supports a stronger preference claim.\n"
        "4. TARGET EVIDENCE may be used only to describe characteristics of the recommended item, "
        "never to infer what the user likes.\n"
        "5. Do not infer that the user has a preference simply because reviewers of the "
        "recommended item liked a feature.\n"
        f"6. {connect_phrase} to the recommended item when "
        "a supported relationship exists between them.\n"
        f"7. If no clear relationship exists {relationship_phrase}, do not invent one or infer a broader "
        f"preference. State cautiously that {abstain_phrase}, but that the available information does "
        "not support a more specific user-facing reason.\n"
        "8. Do not copy sentences directly from the evidence, and do not quote review text verbatim.\n"
        "9. Do not mention Integrated Gradients, evidence, reviews, retrieval, or other technical "
        "system details to the user.\n"
        "10. Write 2 to 4 sentences. When a supported relationship exists, start with 'This item was "
        "recommended because'. When no clear relationship is supported, use cautious wording (per rule 7) "
        "instead of manufacturing a reason.\n"
        "11. Do not repeat the same word, phrase, or item id more than once."
    )


def build_grounded_prompt_v2(
    user_id: str,
    target_item_id: str,
    target_item_text: str,
    user_evidence_texts: List[str],
    target_evidence_docs: List[Dict],
    guided: bool = True,
    extra_instruction: str = "",
) -> str:
    """Addresses a failure mode found by manual inspection of real gpt-4o-mini
    output (documented in src/eval/personalization.py): v1's single undifferentiated
    "Supporting evidence" list lets the generator read a user preference off reviews
    of the TARGET item (e.g. "the user prefers Gillette/shaving products", for a user
    whose actual history is hand cream and grooming tape). v2 structurally separates
    what the generator is allowed to say about the USER (only from the IG-selected
    influential history's own text) from what it may say about the ITEM (only from
    the item's own title/description plus retrieved target-item evidence), and gives
    it an explicit escape hatch to decline inventing a specific preference when the
    two don't semantically connect -- rather than always manufacturing one. Evidence
    sourcing (attribution-guided retrieval) is unchanged from v1; only the prompt
    framing differs, so this is a controlled comparison of prompt design, not a new
    retrieval experiment.

    USER EVIDENCE is deliberately NOT presented as proof of preference (rule 3): IG
    establishes that a historical interaction influenced SASRec's score for the
    target, not that the user necessarily likes that item or its attributes --
    conflating "influenced the model" with "the user prefers this category" would
    overclaim what attribution actually licenses. Rule 7's abstention wording is
    intentionally still user-facing ("your previous interactions influenced this
    recommendation") rather than vague-but-still-confident boilerplate ("your recent
    activity suggests..."), so that declining to invent a specific reason doesn't
    just become a softer-sounding way of inventing one anyway.

    `guided` controls whether USER EVIDENCE is described as IG-selected influential
    history (True, attribution_retrieval_v2) or the user's unfiltered raw history
    (False, retrieval_only_v2) -- see _grounding_instructions_v2() for why this
    can't just be the same wording with different data plugged in: claiming raw,
    unguided history "influenced the recommendation" would be exactly the kind of
    unsupported claim this prompt exists to prevent, just introduced by the prompt
    itself rather than the generator.
    """
    user_evidence_label = (
        "USER EVIDENCE (interactions identified as influential to the recommender's prediction for this user)"
        if guided else
        "USER EVIDENCE (the user's raw recent history, unfiltered, no relevance ranking)"
    )
    user_evidence_str = "\n".join(f"- {t}" for t in user_evidence_texts) if user_evidence_texts else "- (no history available)"
    target_evidence_str = "\n".join(f"- Evidence {i + 1}: {d['text']}" for i, d in enumerate(target_evidence_docs))
    if not target_evidence_str:
        target_evidence_str = "- (no evidence retrieved)"

    prompt = f"""
You are generating an explanation for a recommender system.

TASK
Explain why the recommended item was recommended to this specific user.

User id: {user_id}

{user_evidence_label}:
{user_evidence_str}

RECOMMENDED ITEM
ID: {target_item_id}
{target_item_text}

TARGET EVIDENCE (further describes the recommended item):
{target_evidence_str}

RULES
{_grounding_instructions_v2(guided)}
{extra_instruction}
"""
    return prompt.strip()


def _grounding_instructions_v2_directional() -> str:
    """Same 11 rules as _grounding_instructions_v2(guided=True) (direction-
    aware selection is only ever used on the IG-guided set, so `guided` is
    not a parameter here), with rule 3 extended and one new rule (12) added:
    the generator must respect each USER EVIDENCE item's SUPPORTS/OPPOSES/
    UNCLEAR label rather than treating every listed item as positive
    evidence by default -- the exact failure mode this condition exists to
    test (Experiment 1 found 28.7% of magnitude-top-3 picks were
    net-negative; nothing in the original v2 prompt told the generator
    that).

    Rule 12 explicitly defines what SUPPORTS/OPPOSES mean, since those words
    on their own could read to the LLM (and to a human skimming the prompt)
    as a claim about user preference, when a negative signed IG value only
    means the interaction's attribution-space contribution to the target
    score was negative relative to the zero baseline and chosen integration
    path -- a narrower, model-internal fact. The label names are kept for
    readability (not e.g. POSITIVE_SCORE_CONTRIBUTION) but are now defined
    in-prompt as attribution directions, not user-preference claims."""
    return (
        "1. Your explanation must focus on why this item is relevant to THIS USER, not merely "
        "why the item is good on its own.\n"
        "2. Claims about the user's preferences or history must be supported ONLY by USER EVIDENCE.\n"
        "3. USER EVIDENCE identifies historical interactions that influenced the recommendation, each "
        "labeled SUPPORTS, OPPOSES, or UNCLEAR relative to this recommendation (see rule 12 for what "
        "these labels mean and do not mean). Prefer factual wording such as 'your previous interaction "
        "with...' unless the USER EVIDENCE itself supports a stronger preference claim.\n"
        "4. TARGET EVIDENCE may be used only to describe characteristics of the recommended item, "
        "never to infer what the user likes.\n"
        "5. Do not infer that the user has a preference simply because reviewers of the "
        "recommended item liked a feature.\n"
        "6. Connect at least one influential historical interaction to the recommended item when "
        "a supported relationship exists between them.\n"
        "7. If no clear relationship exists between the influential history and the recommended item, "
        "do not invent one or infer a broader preference. State cautiously that the recommendation was "
        "influenced by the listed historical interactions, but that the available information does "
        "not support a more specific user-facing reason.\n"
        "8. Do not copy sentences directly from the evidence, and do not quote review text verbatim.\n"
        "9. Do not mention Integrated Gradients, evidence, reviews, retrieval, attribution, or other "
        "technical system details to the user.\n"
        "10. Write 2 to 4 sentences. When a supported relationship exists, start with 'This item was "
        "recommended because'. When no clear relationship is supported, use cautious wording (per rule 7) "
        "instead of manufacturing a reason.\n"
        "11. Do not repeat the same word, phrase, or item id more than once.\n"
        "12. DEFINITION of the USER EVIDENCE labels: SUPPORTS means this interaction has a positive "
        "signed Integrated Gradients contribution to the target recommendation score, relative to the "
        "attribution baseline and integration path used. OPPOSES means that contribution is negative. "
        "UNCLEAR means the contribution is too small, relative to this user's other interactions, to "
        "call either way. These labels describe an internal attribution computation, NOT the user's "
        "personal opinion of the item and NOT an independent causal explanation of why the "
        "recommendation was made -- do not claim the user liked, disliked, or was motivated by an item "
        "beyond what its label supports. An item labeled SUPPORTS may be described as a reason that "
        "favors the recommendation. An item labeled OPPOSES must NOT be described as a reason that "
        "favors the recommendation -- if you mention it, state plainly that it does not align with, or "
        "works against, the recommendation. An item labeled UNCLEAR must not be described as clearly "
        "supporting or opposing the recommendation. Do not silently relabel or ignore these directions."
    )


def build_grounded_prompt_v2_directional(
    user_id: str,
    target_item_id: str,
    target_item_text: str,
    user_evidence_items: List[Tuple[str, str]],
    target_evidence_docs: List[Dict],
    extra_instruction: str = "",
) -> str:
    """Condition D: identical shape to build_grounded_prompt_v2(guided=True)
    -- same evidence sourcing, same TARGET EVIDENCE handling, same rule
    numbering where unchanged -- except USER EVIDENCE carries an explicit
    SUPPORTS/OPPOSES/UNCLEAR label per item (see
    src/explain/attribution.py's classify_signed_direction(), same relative-
    threshold convention as the offline signed-attribution audit) and rule
    12 tells the generator what to do with that label. `user_evidence_items`
    is a list of (item_text, direction_label) pairs, SAME items as
    Condition C's selection (see src/generate_explanations.py) -- this
    function does not select evidence, only renders direction labels for
    whatever was selected upstream.
    """
    user_evidence_label = "USER EVIDENCE (interactions identified as influential to the recommender's prediction for this user, each labeled with its attribution direction -- see rule 12 for what the label does and does not mean)"
    if user_evidence_items:
        user_evidence_str = "\n".join(f"- [{direction.upper()}] {text}" for text, direction in user_evidence_items)
    else:
        user_evidence_str = "- (no history available)"
    target_evidence_str = "\n".join(f"- Evidence {i + 1}: {d['text']}" for i, d in enumerate(target_evidence_docs))
    if not target_evidence_str:
        target_evidence_str = "- (no evidence retrieved)"

    prompt = f"""
You are generating an explanation for a recommender system.

TASK
Explain why the recommended item was recommended to this specific user.

User id: {user_id}

{user_evidence_label}:
{user_evidence_str}

RECOMMENDED ITEM
ID: {target_item_id}
{target_item_text}

TARGET EVIDENCE (further describes the recommended item):
{target_evidence_str}

RULES
{_grounding_instructions_v2_directional()}
{extra_instruction}
"""
    return prompt.strip()


def build_prompt(variant: str, **kwargs) -> str:
    """Dispatch helper used by src/generate_explanations.py to keep the CLI variant-agnostic.
    `extra_instruction` is optional and used by the quality gate's retry (see
    src/explain/quality_gate.py) to append a stronger anti-copy directive without
    duplicating each variant's base prompt text."""
    extra_instruction = kwargs.get("extra_instruction", "")
    if variant == "raw_history":
        return build_prompt_raw_history(
            kwargs["user_id"], kwargs["target_item_id"], kwargs["target_item_text"], kwargs["raw_history_texts"],
            extra_instruction=extra_instruction,
        )
    if variant == "retrieval_only":
        return build_grounded_prompt(
            kwargs["user_id"], kwargs["target_item_id"], kwargs["history_item_ids"], kwargs["evidence_docs"], guided=False,
            extra_instruction=extra_instruction,
        )
    if variant == "attribution_retrieval":
        return build_grounded_prompt(
            kwargs["user_id"], kwargs["target_item_id"], kwargs["history_item_ids"], kwargs["evidence_docs"], guided=True,
            extra_instruction=extra_instruction,
        )
    if variant == "attribution_retrieval_v2_top10_directional":
        return build_grounded_prompt_v2_directional(
            kwargs["user_id"], kwargs["target_item_id"], kwargs["target_item_text"],
            kwargs["user_evidence_items"], kwargs["evidence_docs"],
            extra_instruction=extra_instruction,
        )
    if variant in ("attribution_retrieval_v2", "retrieval_only_v2"):
        # same prompt structure for both -- build_grounded_prompt_v2 is generic
        # over what counts as "user evidence"; attribution_retrieval_v2 passes
        # IG-selected influential-item text (guided=True), retrieval_only_v2
        # passes raw history text (guided=False) -- see
        # src/generate_explanations.py call sites. Both v1 counterparts shared
        # the same bare-history-id/undifferentiated-evidence structure that v2
        # was built to fix, so both get the same fix; `guided` only changes how
        # USER EVIDENCE is labeled/described (see _grounding_instructions_v2),
        # not the prompt's overall shape.
        return build_grounded_prompt_v2(
            kwargs["user_id"], kwargs["target_item_id"], kwargs["target_item_text"],
            kwargs["user_evidence_texts"], kwargs["evidence_docs"],
            guided=(variant == "attribution_retrieval_v2"),
            extra_instruction=extra_instruction,
        )
    raise ValueError(f"Unknown explanation variant: {variant}")
