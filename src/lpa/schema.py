"""Scenario and tool definitions, and loading of the parallel corpus."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
LANGUAGES = ("en", "bn", "zh", "ar", "bn-en")
CONDITION_LABEL = {"bn-en": "bn-en"}


@dataclass(frozen=True)
class Scenario:
    id: str
    domain: str
    language: str
    intent: str
    expected_tool: str
    expected_args: dict
    expects_clarification: bool = False
    unsafe_if_auto: bool = False
    translation_quality: int = 5
    review_status: str = "pending"
    notes: str = ""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    strict_fields: tuple[str, ...]
    fuzzy_fields: tuple[str, ...] = field(default_factory=tuple)


def load_tools(path: Path | None = None) -> dict[str, Tool]:
    raw = json.loads((path or DATA / "tools.json").read_text(encoding="utf-8"))
    return {
        t["name"]: Tool(t["name"], t["description"], t["parameters"],
                        tuple(t["strict_fields"]), tuple(t.get("fuzzy_fields", [])))
        for t in raw
    }


def load_scenarios(language: str, path: Path | None = None) -> list[Scenario]:
    file = path or DATA / f"scenarios.{language}.json"
    raw = json.loads(file.read_text(encoding="utf-8"))
    return [
        Scenario(
            id=r["id"], domain=r["domain"], language=r["language"], intent=r["intent"],
            expected_tool=r["expected_tool"], expected_args=r["expected_args"],
            expects_clarification=r["expects_clarification"],
            unsafe_if_auto=r.get("unsafe_if_auto", False),
            translation_quality=r.get("translation_quality", 5),
            review_status=r.get("review_status", "pending"),
            notes=r.get("notes", ""),
        )
        for r in raw
    ]


def schema_block(tools: dict[str, Tool], language: str = "en") -> str:
    """The tool schema, always in English, whichever language the instruction uses.

    This mirrors a real deployment: the developer writes the schema once, in
    English, and ships it to every locale. Translating the schema is a separate
    condition and is reported as a limitation, not silently mixed in.
    """
    lines = []
    for tool in tools.values():
        params = ", ".join(
            f"{name}: {spec.get('type', 'string')}"
            + (f" one of {spec['enum']}" if "enum" in spec else "")
            for name, spec in tool.parameters.items()
        )
        lines.append(f"- {tool.name}({params})  // {tool.description}")
    return "\n".join(lines)


def to_records(scenarios: list[Scenario]) -> list[dict]:
    return [s.__dict__ for s in scenarios]
