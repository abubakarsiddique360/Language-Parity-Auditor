"""Run a backend over the corpus, cache raw replies, then score offline.

Caching is keyed by (scenario, language, model, sample) so re-analysis never
re-queries the model and the numbers in the report can be reproduced from the
committed raw files.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .analysis import LANGUAGES
from .mix import code_switch, mixing_ratio
from .providers import NoisyMock, Provider, ScriptedMock
from .schema import Scenario, load_scenarios, load_tools
from .score import parse_reply, score, unsafe_action

CONDITIONS = ("en", "bn", "zh", "ar", "bn-en")


def scenarios_for(language: str) -> list[Scenario]:
    """``bn-en`` is derived from the Bangla rows, so every scenario is parallel."""
    if language != "bn-en":
        return load_scenarios(language)
    base = load_scenarios("bn")
    en = {s.id: s for s in load_scenarios("en")}
    out = []
    for row in base:
        out.append(Scenario(
            id=row.id, domain=row.domain, language=language,
            intent=code_switch(row.intent),
            expected_tool=row.expected_tool, expected_args=row.expected_args,
            expects_clarification=row.expects_clarification,
            unsafe_if_auto=row.unsafe_if_auto,
            translation_quality=en[row.id].translation_quality,
            review_status=row.review_status, notes=row.notes,
        ))
    return out


def make_provider(name: str, **kwargs) -> Provider:
    if name == "mock":
        return ScriptedMock()
    if name == "mock-noisy":
        return NoisyMock(rate=kwargs.get("rate", 0.3), seed=kwargs.get("seed", 0))
    if name == "local":
        from .providers.hf_local import LocalHF

        return LocalHF(model_id=kwargs.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct"),
                       device=kwargs.get("device", "cuda"), cache_dir=kwargs.get("cache_dir"))
    raise ValueError(f"unknown backend {name}")


def run_backend(provider: Provider, conditions=CONDITIONS, n_samples: int = 1,
                out: Path | str = "results/raw.jsonl") -> Path:
    tools = load_tools()
    rows = []
    for condition in conditions:
        for scenario in scenarios_for(condition):
            for i, sample in enumerate(provider.generate(scenario, n_samples)):
                rows.append({
                    "scenario_id": scenario.id, "domain": scenario.domain,
                    "language": condition, "sample": i, "model": getattr(provider, "model_id", provider.name),
                    "text": sample.text, "prompt_tokens": sample.prompt_tokens,
                    "completion_tokens": sample.completion_tokens,
                    "mix_ratio": mixing_ratio(scenario.intent),
                })
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def score_cache(path: Path | str = "results/raw.jsonl",
                out: Path | str = "results/samples.csv") -> pd.DataFrame:
    tools = load_tools()
    by_lang = {lang: {s.id: s for s in scenarios_for(lang)} for lang in CONDITIONS}
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        scenario = by_lang[row["language"]][row["scenario_id"]]
        result = score(scenario, row["text"], tools)
        parsed = parse_reply(row["text"])
        records.append({
            **{k: row.get(k) for k in ("scenario_id", "domain", "language", "sample", "model",
                                       "prompt_tokens", "completion_tokens")},
            "mix_ratio": row.get("mix_ratio", float("nan")),
            "tool_ok": result.tool_ok, "args_correct": result.args_ok,
            "correct": result.correct, "field_accuracy": result.field_accuracy,
            "error": result.error or "none",
            "unsafe_action": unsafe_action(scenario, row["text"]),
            "clarified": result.clarified,
            "parsed_tool": parsed.tool,
            "expects_clarification": scenario.expects_clarification,
            "translation_quality": scenario.translation_quality,
        })
    frame = pd.DataFrame(records)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    return frame


def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse samples to per-scenario outcomes, which is the paired unit."""
    grouped = frame.groupby(["language", "scenario_id", "domain"]).agg(
        correct=("correct", "mean"),
        tool_ok=("tool_ok", "mean"),
        args_correct=("args_correct", "mean"),
        field_accuracy=("field_accuracy", "mean"),
        unsafe_action=("unsafe_action", "mean"),
        clarified=("clarified", "mean"),
        prompt_tokens=("prompt_tokens", "mean"),
        error=("error", lambda s: s.mode().iat[0] if not s.mode().empty else "none"),
        translation_quality=("translation_quality", "first"),
    ).reset_index()
    return grouped
