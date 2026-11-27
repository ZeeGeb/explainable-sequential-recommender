# file: src/explain/generator.py
"""
Instruction-tuned transformer used to verbalize retrieved evidence into a
grounded natural-language explanation (methodology: "Transformer-based
explanation generator"). FLAN-T5 is used zero-shot / few-shot via prompting;
no fine-tuning is performed, so the contribution stays attributable to
evidence selection rather than to a customized generator.

`no_repeat_ngram_size`/`repetition_penalty` guard against beam search's
known degenerate-loop failure mode (repeating the same short phrase to the
token limit) without changing the model or evidence pipeline.
"""

from __future__ import annotations

from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class FLANGenerator:
    def __init__(self, model_name: str = "google/flan-t5-base", device: str = "cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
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
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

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
            inputs = self.tokenizer(batch, return_tensors="pt", truncation=True, max_length=1024, padding=True).to(self.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=num_beams,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    repetition_penalty=repetition_penalty,
                )
            results.extend(self.tokenizer.batch_decode(outputs, skip_special_tokens=True))
        return results
