# file: src/eval/semantic/evidence_registry.py
"""
Builds provenance-tagged evidence records for semantic claim verification
(Experiment 4 of the claim-level evaluation plan). Each explanation record is
mapped to exactly the evidence sources a claim about it is PERMITTED to cite:

  - user_evidence: what may support a user_history/user_preference/
    causal_connection claim.
  - target_evidence: retrieved reviews -- what may support a target_product
    claim.
  - target_metadata: the recommended item's own title/description -- also
    permitted for target_product claims.

This is the "provenance-aware evaluation" the plan calls for: a review of the
target item can describe the target item, but it can never establish what
the USER has done -- that is exactly the failure mode (the Gillette/hand-
cream case) the whole evaluation upgrade exists to catch.

TWO parallel user-evidence sets are built, answering two different
questions -- conflating them would undermine the whole V1-vs-V2 comparison:
  - user_evidence_record: the user's TRUE history/IG-influential items,
    reconstructed directly from the data pipeline (same load_sequences/
    build_vocab/build_user_sequences/temporal_split/item_text_lookup
    functions src/generate_explanations.py itself uses). Answers "is this
    claim factually correct according to the underlying data?"
  - user_evidence_prompt: ONLY the text actually rendered into that specific
    explanation's saved prompt. Answers "was this claim actually grounded in
    what the generator was given?" v1's retrieval_only/attribution_retrieval
    prompts only ever show bare history item IDs, never text -- so
    user_evidence_prompt for those rows has item_ids but EMPTY text, meaning
    a user-claim can be factually true (supported by user_evidence_record)
    while being ungrounded in what v1 actually supplied (insufficient
    against user_evidence_prompt). That gap IS the v1->v2 finding; collapsing
    the two into one evidence set would hide it.

target_evidence is NOT split into record/prompt variants: evidence_docs
(retrieved reviews) are rendered into the prompt in full in every variant
and version that uses them, by construction -- there is no v1-only
truncation-to-bare-IDs gap on the target side the way there is for user
evidence, so a single target_evidence list already represents "what was
shown."
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from src.data.sequence import load_sequences, build_vocab, build_user_sequences, temporal_split
from src.generate_explanations import item_text_lookup

_V2_USER_EVIDENCE_RE = re.compile(r"USER EVIDENCE.*?:\n(.*?)\n\nRECOMMENDED ITEM", re.DOTALL)
_V1_RAW_HISTORY_RE = re.compile(r"User's raw recent history.*?:\n(.*?)\n\nWrite", re.DOTALL)
_V1_HISTORY_IDS_RE = re.compile(r"(?:Most influential past item ids \(attribution-identified\)|Recent past item ids):\s*(.*)")
_V2_RECOMMENDED_ITEM_RE = re.compile(r"RECOMMENDED ITEM\nID:\s*\S+\n(.*?)\n\nTARGET EVIDENCE", re.DOTALL)
_RAW_HISTORY_TARGET_RE = re.compile(r"Recommended item:\s*\S+\s*\((.*?)\)\n")


def _base_variant(variant: str) -> str:
    return variant[:-3] if variant.endswith("_v2") else variant


def parse_prompt_user_evidence(prompt: str, base_variant: str) -> List[Dict]:
    """Reconstructs ONLY what was textually visible to the generator for the
    user-evidence section of this specific saved prompt. Bare-ID-only
    variants (v1 retrieval_only/attribution_retrieval) correctly return
    entries with text="" -- there is nothing more to recover, that absence
    of text is the real, documented state of that prompt.
    """
    m = _V2_USER_EVIDENCE_RE.search(prompt)
    if m:
        bullets = [b[2:].strip() for b in m.group(1).split("\n") if b.startswith("- ")]
        return [{"id": f"user_{i}", "item_id": None, "text": t} for i, t in enumerate(bullets)]

    if base_variant == "raw_history":
        m = _V1_RAW_HISTORY_RE.search(prompt)
        if not m:
            return []
        block = m.group(1)
        bullets = [(b[1:] if b.startswith("-") else b).strip() for b in block.split("\n-") if b.strip()]
        return [{"id": f"user_{i}", "item_id": None, "text": t} for i, t in enumerate(bullets)]

    # v1 retrieval_only / attribution_retrieval: bare item ids only, no text ever rendered
    m = _V1_HISTORY_IDS_RE.search(prompt)
    if not m or "none identified" in m.group(1).lower():
        return []
    ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
    return [{"id": f"user_{i}", "item_id": iid, "text": ""} for i, iid in enumerate(ids)]


def parse_prompt_target_metadata(prompt: str, base_variant: str) -> Dict:
    """v1 grounded variants (retrieval_only/attribution_retrieval) never show
    the target item's own text separately (only "Recommended item id: X") --
    the only target-side text available to the generator there is whatever
    appears inside the retrieved evidence passages (target_evidence),
    already captured separately. raw_history and v2 variants DO show it
    directly and it is parsed here.
    """
    m = _V2_RECOMMENDED_ITEM_RE.search(prompt)
    if m:
        return {"id": "target_meta", "text": m.group(1).strip()}
    if base_variant == "raw_history":
        m = _RAW_HISTORY_TARGET_RE.search(prompt)
        if m:
            return {"id": "target_meta", "text": m.group(1).strip()}
    return {"id": "target_meta", "text": ""}


class EvidenceIndex:
    """One instance per dataset config -- reused across all (model, variant,
    version) combinations, since the underlying users/items/history are the
    same regardless of which generator or prompt version produced the
    explanation being evaluated.
    """

    def __init__(self, cfg: Dict):
        df = load_sequences(cfg["dataset"]["processed_csv"])
        self.item2idx = build_vocab(df)
        self.idx2item = {v: k for k, v in self.item2idx.items()}
        self.item_texts = item_text_lookup(df)
        self.seq_len = cfg["model"]["seq_len"]
        user_seqs = build_user_sequences(df, self.item2idx, self.seq_len)
        self.train_seq, _, self.test_target = temporal_split(user_seqs)

    def raw_history_texts(self, user_id: str, k: int = 10) -> List[Dict]:
        hist = self.train_seq.get(user_id, [])[-self.seq_len:]
        ids = [self.idx2item[i] for i in hist if i != 0][-k:]
        return [{"item_id": i, "text": self.item_texts.get(i, "")} for i in ids]

    def item_text(self, item_id: str) -> str:
        return self.item_texts.get(item_id, "")


# Explicit allowlist of every base_variant this project currently knows
# about, mapped to which "record" (ground-truth) evidence source it uses.
# Deliberately an enumerated allowlist, not a prefix/substring test: an
# equality check (`== "attribution_retrieval"`) silently fell through to
# the wrong branch for three new ablation variants
# (attribution_retrieval_top10, attribution_retrieval_top10_directional,
# attribution_retrieval_directional) -- confirmed to NOT affect
# judgement_prompt/G_prompt/UPR_pooled (parse_prompt_user_evidence() parses
# the saved prompt text directly, independent of variant name), but DID
# corrupt judgement_record, cited_item_id, and ig_reference_aligned for
# every claim from those three variants. A looser `startswith(...)` fix
# would have closed this specific gap but reopened the same class of risk
# for the next new variant name whose author forgets to check this file.
# An unrecognized base_variant now raises immediately instead of silently
# choosing either branch -- seeing this exception IS the fix working as
# intended, not a bug to work around.
_INFLUENTIAL_ITEMS_RECORD_VARIANTS = frozenset({
    "attribution_retrieval",
    "attribution_retrieval_top10",
    "attribution_retrieval_top10_directional",
    "attribution_retrieval_directional",
})
_RAW_HISTORY_RECORD_VARIANTS = {
    "raw_history": 10,
    "retrieval_only": 10,
    # recent_10's shown evidence is the user's last 10 (identical count to
    # the other two rows above) -- but recent_3's is only the last 3 (see
    # src/generate_explanations.py's recent_3_texts derivation). If this
    # mapping used a single fixed k=10 for both (as a plain set/frozenset
    # membership check would force), recent_3's "record" ground truth would
    # wrongly include items 4-10 of the user's history -- items recent_3
    # never actually showed the generator -- silently corrupting the
    # record-vs-prompt distinction this file's module docstring describes,
    # specifically for this variant. Per-variant k keeps that distinction
    # correct for both.
    "recent_10": 10,
    "recent_3": 3,
}


def build_evidence_record(record: Dict, variant: str, evidence_index: EvidenceIndex) -> Dict:
    """record: one entry from an explanations_<variant>.json file (any
    generator/version). Returns both evidence views (see module docstring)
    plus the single target_evidence list shared by both.
    """
    base_variant = _base_variant(variant)
    user_id = record["user_id"]
    target_item_id = record["target_item_id"]

    if base_variant in _INFLUENTIAL_ITEMS_RECORD_VARIANTS:
        influential_ids = record.get("influential_item_ids", [])
        user_evidence_record = [
            {"id": f"user_{i}", "item_id": iid, "text": evidence_index.item_text(iid)}
            for i, iid in enumerate(influential_ids)
        ]
    elif base_variant in _RAW_HISTORY_RECORD_VARIANTS:
        raw = evidence_index.raw_history_texts(user_id, k=_RAW_HISTORY_RECORD_VARIANTS[base_variant])
        user_evidence_record = [
            {"id": f"user_{i}", "item_id": r["item_id"], "text": r["text"]}
            for i, r in enumerate(raw)
        ]
    else:
        raise ValueError(
            f"Unrecognized base_variant {base_variant!r} (from variant {variant!r}) -- not in "
            f"_INFLUENTIAL_ITEMS_RECORD_VARIANTS or _RAW_HISTORY_RECORD_VARIANTS. Add it to the "
            f"correct set in src/eval/semantic/evidence_registry.py (and a case to "
            f"tests/test_evidence_registry_variants.py) before processing claims for a new variant -- "
            f"this is the exact bug class that silently corrupted judgement_record/cited_item_id for "
            f"three variants when this check used to be a looser string match."
        )

    user_evidence_prompt = parse_prompt_user_evidence(record.get("prompt", ""), base_variant)
    target_metadata_prompt = parse_prompt_target_metadata(record.get("prompt", ""), base_variant)

    evidence_docs = record.get("evidence_docs", [])
    target_evidence = [
        {"id": f"target_{i}", "item_id": d.get("item_id"), "text": d.get("text", "")}
        for i, d in enumerate(evidence_docs)
    ]

    return {
        "user_evidence_record": user_evidence_record,
        "user_evidence_prompt": user_evidence_prompt,
        "target_evidence": target_evidence,
        "target_metadata_record": {"id": "target_meta", "text": evidence_index.item_text(target_item_id)},
        "target_metadata_prompt": target_metadata_prompt,
    }
