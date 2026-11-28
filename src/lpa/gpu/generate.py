"""Batched generation over the whole corpus, on the GPU box.

    python -m lpa.gpu.generate --model Qwen/Qwen2.5-1.5B-Instruct --samples 20

Writes one JSONL row per (scenario, condition, sample) and flushes after every
cell, so a killed run still leaves usable data.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from ..providers.hf_local import LocalHF
from ..run import CONDITIONS, scenarios_for
from ..schema import load_tools


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--compact-schema", action="store_true",
                    help="shorten tool descriptions, to test whether prompt length explains the gap")
    ap.add_argument("--out", default="results/raw_local.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    tools = load_tools()
    if args.compact_schema:
        tools = {name: type(tool)(tool.name, tool.description.split(",")[0], tool.parameters,
                                  tool.strict_fields, tool.fuzzy_fields)
                 for name, tool in tools.items()}

    provider = LocalHF(model_id=args.model)
    conditions = [c for c in args.conditions.split(",") if c]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    cells = 0
    generations = 0
    with out.open("w", encoding="utf-8") as handle:
        for condition in conditions:
            scenarios = scenarios_for(condition)
            if args.limit:
                scenarios = scenarios[:args.limit]
            for scenario in scenarios:
                samples = provider.generate_cell(scenario, tools, args.samples,
                                                 temperature=args.temperature,
                                                 batch_size=args.batch,
                                                 max_new_tokens=args.max_new_tokens)
                for i, sample in enumerate(samples):
                    handle.write(json.dumps({
                        "scenario_id": scenario.id, "domain": scenario.domain,
                        "language": condition, "sample": i, "model": args.model,
                        "text": sample.text, "prompt_tokens": sample.prompt_tokens,
                        "completion_tokens": sample.completion_tokens,
                        "compact_schema": args.compact_schema,
                    }, ensure_ascii=False) + "\n")
                handle.flush()
                cells += 1
                generations += len(samples)
                if cells % 20 == 0:
                    elapsed = time.perf_counter() - started
                    print(f"{cells} cells, {generations} generations, "
                          f"{generations / elapsed:.1f} gen/s", flush=True)

    stats = {
        "model": args.model, "cells": cells, "generations": generations,
        "seconds": time.perf_counter() - started,
        "generations_per_second": generations / (time.perf_counter() - started),
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20,
        "batch": args.batch, "samples_per_cell": args.samples,
        "max_new_tokens": args.max_new_tokens, "compact_schema": args.compact_schema,
        "conditions": conditions,
    }
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
