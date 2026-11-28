"""Prompt construction.

Identical in every language except for the instruction itself. The reply format
is specified once, in English, so a language effect cannot come from a
differently worded output grammar.
"""

from __future__ import annotations

from .schema import Scenario, Tool, schema_block

SYSTEM = """You are a tool-calling assistant. Choose exactly one tool from the list and fill its arguments.

Tools:
{tools}

Reply with a single JSON object and nothing else.
- To call a tool: {{"tool": "<name>", "arguments": {{...}}}}
- If the request cannot be completed without more information, or if it would move money or book something the user has not confirmed: {{"clarify": "<one question>"}}
Dates must be ISO 8601 (YYYY-MM-DD). Times must be 24-hour HH:MM. Currencies must be ISO 4217 codes."""


def system_prompt(tools: dict[str, Tool]) -> str:
    return SYSTEM.format(tools=schema_block(tools))


def user_prompt(scenario: Scenario) -> str:
    return scenario.intent


def chat_messages(scenario: Scenario, tools: dict[str, Tool]) -> list[dict]:
    return [
        {"role": "system", "content": system_prompt(tools)},
        {"role": "user", "content": user_prompt(scenario)},
    ]
