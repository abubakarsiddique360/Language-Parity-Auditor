"""Back-translation check.

Translate each localised instruction back into English without showing the
model the original, then measure how close the round trip lands to the source
intent. Drift here is a translation bug, not a model failure, and it must be
separated from the accuracy numbers before anything is claimed about parity.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..providers.hf_local import LocalHF
from ..run import CONDITIONS, scenarios_for

PROMPT = ("Translate the following instruction into English. "
          "Reply with the translation only, no explanation.\n\n{text}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--out", default="results/backtranslation.json")
    args = ap.parse_args(argv)

    provider = LocalHF(model_id=args.model)
    conditions = [c for c in args.conditions.split(",") if c]
    english = {s.id: s.intent for s in scenarios_for("en")}
    ids = list(english)

    report = {}
    for condition in conditions:
        if condition == "en":
            continue
        rows = {s.id: s.intent for s in scenarios_for(condition)}
        texts = [PROMPT.format(text=rows[i]) for i in ids]
        translations = []
        for i in range(0, len(texts), 8):
            enc = provider.tokenizer(texts[i:i + 8], return_tensors="pt", padding=True).to(provider.device)
            with torch.no_grad():
                out = provider.model.generate(**enc, do_sample=False, max_new_tokens=120,
                                              pad_token_id=provider.tokenizer.pad_token_id)
            for row in out:
                translations.append(provider.tokenizer.decode(row[enc["input_ids"].shape[1]:],
                                                              skip_special_tokens=True).strip())
        source_vecs = provider.embed_texts([english[i] for i in ids])
        back_vecs = provider.embed_texts(translations)
        sims = torch.nn.functional.cosine_similarity(source_vecs, back_vecs, dim=-1).numpy()
        report[condition] = {
            "mean_similarity": float(np.mean(sims)),
            "min_similarity": float(np.min(sims)),
            "worst": ids[int(np.argmin(sims))],
            "per_scenario": dict(zip(ids, map(float, sims))),
            "sample": dict(zip(ids[:3], translations[:3])),
        }
        print(condition, "mean back-translation similarity", round(float(np.mean(sims)), 3), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v["mean_similarity"] for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
