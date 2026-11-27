# file: src/eval/semantic/claim_extraction.py
"""
Stage 1 of semantic claim verification (Experiment 4): breaks a generated
explanation into atomic factual claims via a structured GPT-4o-mini call,
each tagged with a claim type that determines which evidence source is
PERMITTED to verify it later (see evidence_registry.py) -- this is the
provenance-aware check the plan calls for: a user_history claim may only be
checked against the user's own history, never target-item reviews.

Deliberately a separate stage from judging (entailment_judge.py), per the
plan's architecture: extraction only identifies and types claims; it does
not see the evidence and cannot be accused of grading its own extraction.

Uses response_format={"type": "json_object"} (not a bare JSON array) because
OpenAI's JSON mode requires a top-level object -- the schema wraps the claim
list as {"claims": [...]}.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

CLAIM_TYPES = {"user_history", "user_preference", "target_product", "causal_connection", "other"}

EXTRACTION_PROMPT = """You are analyzing an AI-generated recommendation explanation to extract its individual atomic factual claims.

EXPLANATION:
\"\"\"{explanation}\"\"\"

Break this explanation into its individual atomic factual claims. An atomic claim makes exactly ONE factual assertion -- split compound sentences (e.g. "you bought X, prefer Y, and it has Z" is three separate claims).

For each claim, classify its type:
- user_history: asserts the user interacted with / purchased / viewed / reviewed something specific in the past
- user_preference: asserts the user likes, prefers, or has an interest in some attribute or category
- target_product: asserts a fact about the recommended item itself (its features, quality, what reviewers say about it)
- causal_connection: asserts that something in the user's history is WHY this item was recommended
- other: generic filler or framing with no independently checkable factual content (e.g. "this is a great choice")

Respond with ONLY a JSON object of this exact shape, no other text:
{{"claims": [{{"claim_text": "...", "claim_type": "..."}}, ...]}}

If the explanation contains no checkable factual claims at all, return {{"claims": []}}.
"""


def extract_claims(client, explanation: str, model: str = "gpt-4o-mini", max_retries: int = 4) -> List[Dict]:
    prompt = EXTRACTION_PROMPT.format(explanation=explanation)
    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(response.choices[0].message.content)
            claims = parsed.get("claims", [])
            return [
                {"claim_text": c["claim_text"], "claim_type": c["claim_type"] if c.get("claim_type") in CLAIM_TYPES else "other"}
                for c in claims
                if isinstance(c, dict) and "claim_text" in c
            ]
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Claim extraction failed after {max_retries} attempts: {last_error}")
