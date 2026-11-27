# file: src/explain/gpt2_generator.py
"""
Raw GPT-2 (124M, not instruction-tuned), unlike FLAN-T5 and GPT-4o-mini
which are both trained to follow "write an explanation because..." style
instructions zero-shot.

Architecturally different from FLANGenerator in one load-bearing way: GPT-2
is a causal (decoder-only) LM, not a seq2seq (encoder-decoder) one. FLAN-T5
encodes the prompt and decodes a fresh sequence; GPT-2's `generate()`
continues directly from the prompt's own token sequence, so the output
includes the prompt tokens verbatim at the start -- this generate() slices
them off before returning, otherwise the quality gate's extractiveness check
would trivially always fail (the "explanation" would always contain the
entire prompt as a literal prefix, independent of what the model actually
produced).

GPT-2's context window is 1024 tokens total (prompt + generation), much
smaller than FLAN-T5's. The v2 prompts in particular (3 labeled evidence
sections + 11 rules) can approach or exceed that on their own before any
generation budget is left. Truncation is applied from the LEFT (keeps the
END of the prompt -- the RULES block and the most recent evidence --
dropping earlier bullets instead), since for a causal LM the tokens
immediately preceding generation carry the most direct influence over the
continuation; losing an early evidence bullet is a smaller loss than losing
the instructions.

generate()'s signature mirrors FLANGenerator's/OpenAIGenerator's so it plugs
into the existing quality-gate retry logic unchanged.
"""

from __future__ import annotations

from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class GPT2Generator:
    def __init__(self, model_name: str = "gpt2", device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.truncation_side = "left"
        # left-padding is required (not just left-truncation) for batch
        # generation with a causal LM: with right-padding, every sequence's
        # new tokens would be generated starting at the same absolute
        # position (the batch's max length) regardless of that sequence's
        # real length, corrupting position embeddings for shorter prompts.
        # generate() (single-prompt, no padding) is unaffected either way;
        # this only matters for generate_batch().
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.device = device
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        num_beams: int = 4,
        no_repeat_ngram_size: int = 3,
        repetition_penalty: float = 1.3,
    ) -> str:
        max_prompt_tokens = 1024 - max_new_tokens
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=max_prompt_tokens
        ).to(self.device)
        input_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        # slice off the echoed prompt tokens -- causal generate() returns
        # [prompt_tokens, new_tokens], unlike FLAN-T5's seq2seq output which
        # is only the new sequence
        new_tokens = outputs[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 96,
        num_beams: int = 4,
        batch_size: int = 8,
        no_repeat_ngram_size: int = 3,
        repetition_penalty: float = 1.3,
    ) -> List[str]:
        results = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            max_prompt_tokens = 1024 - max_new_tokens
            inputs = self.tokenizer(
                batch, return_tensors="pt", truncation=True, max_length=max_prompt_tokens, padding=True
            ).to(self.device)
            input_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=num_beams,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            for row in outputs:
                new_tokens = row[input_len:]
                results.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
        return results
