"""CLI: run a backend, score the cache, and produce the analysis artefacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import (
    LANGUAGES,
    mixed_effect_check,
    paired_tests,
    parity_gap,
    summary,
    token_correlation,
)
from .run import aggregate, make_provider, run_backend, score_cache
from .taxonomy import describe


def cmd_run(args: argparse.Namespace) -> None:
    provider = make_provider(args.backend, model_id=args.model, device=args.device,
                             rate=args.error_rate, seed=0)
    path = run_backend(provider, conditions=args.conditions.split(","),
                       n_samples=args.samples, out=args.out)
    print(f"wrote {path}")


def cmd_score(args: argparse.Namespace) -> None:
    frame = score_cache(args.raw, args.out)
    print(frame.groupby("language")[["correct", "tool_ok", "args_correct"]].mean().to_string())


def cmd_analyse(args: argparse.Namespace) -> None:
    import pandas as pd

    samples = pd.read_csv(args.samples)
    frame = aggregate(samples)
    table = summary(frame)
    tests = paired_tests(frame)
    gaps = {
        "tool": parity_gap(frame, "tool_ok", rng=args.seed),
        "args": parity_gap(frame, "args_correct", rng=args.seed),
        "unsafe": parity_gap(frame, "unsafe_action", rng=args.seed),
    }
    tokens = token_correlation(frame, rng=args.seed)
    tokens_by_language = {
        lang: token_correlation(block.reset_index(drop=True), n_boot=800, rng=args.seed)
        for lang, block in frame.groupby("language")
    }
    try:
        gee = mixed_effect_check(frame).to_dict(orient="records")
    except Exception as exc:  # noqa: BLE001 - reported, not swallowed
        gee = [{"error": f"{type(exc).__name__}: {exc}"}]

    payload = {
        "languages": list(LANGUAGES),
        "summary": table.to_dict(orient="records"),
        "paired_tests": tests.to_dict(orient="records"),
        "parity_gaps": gaps,
        "token_correlation": tokens,
        "token_correlation_by_language": tokens_by_language,
        "composition": samples["error"].value_counts().to_dict(),
        "taxonomy": describe(),
        "gee": gee,
        "n_scenarios": int(frame["scenario_id"].nunique()),
        "samples_per_cell": int(len(samples) / (frame["scenario_id"].nunique() * len(frame["language"].unique()))),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("parity_gaps", "token_correlation")}, indent=2))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="lpa")
    sub = ap.add_subparsers(required=True)

    r = sub.add_parser("run", help="generate replies with one backend")
    r.add_argument("--backend", default="mock")
    r.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    r.add_argument("--device", default="cuda")
    r.add_argument("--conditions", default=",".join(LANGUAGES))
    r.add_argument("--samples", type=int, default=1)
    r.add_argument("--error-rate", type=float, default=0.3)
    r.add_argument("--out", default="results/raw.jsonl")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("score", help="score a raw cache")
    s.add_argument("--raw", default="results/raw.jsonl")
    s.add_argument("--out", default="results/samples.csv")
    s.set_defaults(func=cmd_score)

    a = sub.add_parser("analyse", help="tables, tests and parity gaps")
    a.add_argument("--samples", default="results/samples.csv")
    a.add_argument("--out", default="results/summary.json")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_analyse)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
