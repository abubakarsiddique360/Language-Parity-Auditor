"""Local Hugging Face backend: batched generation on one GPU.

Twenty samples per cell is what turns a language difference into an estimate
with an interval. Batched, that is minutes on a T4; one at a time it is an
afternoon, which is the whole reason this module exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..prompts import chat_messages
from ..schema import Scenario, Tool
from .base import Provider, Sample


class LocalHF(Provider):
    name = "local"

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", device: str = "cuda",
                 dtype: str = "float16", cache_dir: str | None = None):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, cache_dir=cache_dir, torch_dtype=torch_dtype).to(self.device).eval()
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _render(self, scenario: Scenario, tools: dict[str, Tool]) -> tuple[str, int]:
        messages = chat_messages(scenario, tools)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        n_tokens = len(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return text, n_tokens

    @torch.no_grad()
    def generate_cell(self, scenario: Scenario, tools: dict[str, Tool], n_samples: int,
                      temperature: float = 0.7, top_p: float = 0.95,
                      max_new_tokens: int = 256, batch_size: int = 25) -> list[Sample]:
        """One (scenario, language) cell: ``n_samples`` independent replies."""
        prompt, prompt_tokens = self._render(scenario, tools)
        out: list[Sample] = []
        remaining = n_samples
        while remaining > 0:
            b = min(batch_size, remaining)
            enc = self.tokenizer([prompt] * b, return_tensors="pt", padding=True).to(self.device)
            generated = self.model.generate(
                **enc, do_sample=temperature > 0, temperature=temperature, top_p=top_p,
                num_return_sequences=1, max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            for row in generated:
                text = self.tokenizer.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                out.append(Sample(text=text, prompt_tokens=prompt_tokens,
                                  completion_tokens=int(row.shape[0] - enc["input_ids"].shape[1])))
            remaining -= b
        return out

    @torch.no_grad()
    def embed_texts(self, texts: list[str], batch_size: int = 16) -> torch.Tensor:
        """Mean-pooled last hidden state, fp32, for the representation analysis."""
        vectors = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i:i + batch_size]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True, truncation=True,
                                 max_length=256).to(self.device)
            hidden = self.model(**enc, output_hidden_states=True).hidden_states[-1]
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-6)
            vectors.append(pooled.float().cpu())
        return torch.cat(vectors)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
