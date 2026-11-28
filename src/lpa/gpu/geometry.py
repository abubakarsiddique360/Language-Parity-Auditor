"""Does representation distance predict the parity gap?

Encode the same intent in every language with the reporting model itself, and
measure how far each language sits from English. If the language furthest from
English is also the one with the largest accuracy drop, the gap has a geometric
explanation, and a fix becomes measurable before deployment rather than after.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..providers.hf_local import LocalHF
from ..run import CONDITIONS, scenarios_for


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--out", default="results/geometry.json")
    args = ap.parse_args(argv)

    provider = LocalHF(model_id=args.model)
    conditions = [c for c in args.conditions.split(",") if c]
    texts = {c: [s.intent for s in scenarios_for(c)] for c in conditions}
    ids = [s.id for s in scenarios_for(conditions[0])]

    embeddings = {}
    for condition in conditions:
        embeddings[condition] = provider.embed_texts(texts[condition])
        print(f"embedded {condition}: {tuple(embeddings[condition].shape)}", flush=True)

    reference = embeddings[conditions[0]]
    alignment = {}
    for condition in conditions:
        sim = torch.nn.functional.cosine_similarity(reference, embeddings[condition], dim=-1)
        alignment[condition] = sim.numpy()

    payload = {
        "model": args.model,
        "scenarios": ids,
        "mean_alignment": {c: float(np.mean(v)) for c, v in alignment.items()},
        "median_alignment": {c: float(np.median(v)) for c, v in alignment.items()},
        "per_scenario": {c: dict(zip(ids, map(float, v))) for c, v in alignment.items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["mean_alignment"], indent=2))


if __name__ == "__main__":
    main()
