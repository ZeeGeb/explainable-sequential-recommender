# file: src/explain/openai_generator.py
"""
OpenAI-backed generator, used as a drop-in alternative to FLANGenerator
(src/explain/generator.py) for the explanation-generation stage. No other
stage changes: SASRec, Integrated Gradients, and FAISS retrieval are all
unaffected, and the exact same prompts (src/explain/prompts.py) are reused
unchanged -- only the generator is swapped (see
src/generate_explanations.py's get_generator()).

Requires OPENAI_API_KEY set as an environment variable in the shell this is
run from (never hardcoded here, in a config, or passed on the command line,
so it never ends up in a transferred file or a log). Install the dependency
once: pip install openai

generate()'s signature intentionally mirrors FLANGenerator's so it plugs
into the existing quality-gate retry logic (src/explain/quality_gate.py)
without any changes there: `repetition_penalty` (a HuggingFace decoding
concept, not an OpenAI API parameter) is mapped onto OpenAI's
`frequency_penalty` as an approximate equivalent -- the two mechanisms
aren't identical, but both discourage repeating already-used tokens, which
is all the quality gate's retry actually needs. `num_beams` and
`no_repeat_ngram_size` have no OpenAI equivalent and are accepted but
ignored, so the same call signature works against either generator.
Decoding is deterministic (temperature=0.0) to match FLANGenerator's
do_sample=False, keeping the two generators comparable.
"""

from __future__ import annotations

import os
import time
from typing import List


class OpenAIGenerator:
    def __init__(self, model_name: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise SystemExit("The openai package is required: pip install openai") from e

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit(
                "OPENAI_API_KEY is not set. Export it in this shell before running "
                "(e.g. `export OPENAI_API_KEY=...`) -- never hardcode it in a config "
                "or source file."
            )
        self.client = OpenAI(api_key=api_key)
        self.model_name = model_name

    @staticmethod
    def _frequency_penalty_from_repetition_penalty(repetition_penalty: float) -> float:
        # HF repetition_penalty is multiplicative, typically 1.0 (off) to ~1.8 (strong);
        # OpenAI frequency_penalty is additive, -2.0 to 2.0. Rough, monotonic mapping
        # (1.0 -> 0.0, 1.8 -> ~1.6), not an exact equivalence -- good enough for the
        # quality gate's purpose of "meaningfully stronger penalty on retry".
        return max(0.0, min(2.0, (repetition_penalty - 1.0) * 2.0))

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        num_beams: int = 4,             # accepted for interface compatibility with FLANGenerator; unused
        no_repeat_ngram_size: int = 3,  # accepted for interface compatibility; unused
        repetition_penalty: float = 1.3,
        max_retries: int = 4,
    ) -> str:
        frequency_penalty = self._frequency_penalty_from_repetition_penalty(repetition_penalty)
        last_error = None
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_new_tokens,
                    temperature=0.0,  # deterministic, matching FLANGenerator's do_sample=False
                    frequency_penalty=frequency_penalty,
                )
                return (response.choices[0].message.content or "").strip()
            except Exception as e:
                last_error = e
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"OpenAI API call failed after {max_retries} attempts: {last_error}")

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 96,
        num_beams: int = 4,
        no_repeat_ngram_size: int = 3,
        repetition_penalty: float = 1.3,
        batch_size: int = 8,  # unused -- the API has no native batch endpoint; kept for interface parity
    ) -> List[str]:
        return [
            self.generate(p, max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty)
            for p in prompts
        ]
