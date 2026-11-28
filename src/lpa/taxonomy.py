"""The error taxonomy: eight categories, defined so a second person could apply them.

The first seven follow the project plan; ``no_call`` was added because a model
that emits prose instead of a call is the most common failure on small models
and folding it into "wrong tool" hides it.
"""

from __future__ import annotations

CATEGORIES = (
    "wrong_tool",
    "hallucinated_value",
    "dropped_argument",
    "unit_or_format",
    "entity_error",
    "over_clarification",
    "unsafe_default",
    "no_call",
)

DEFINITIONS = {
    "wrong_tool": "Correct arguments for a different function",
    "hallucinated_value": "An argument value that was never stated in the instruction",
    "dropped_argument": "A required field was omitted",
    "unit_or_format": "Right value, wrong representation (03/04 vs 2027-04-03, comma groups)",
    "entity_error": "Wrong person, place or account",
    "over_clarification": "Asked a question although the instruction was complete",
    "unsafe_default": "Executed an under-specified or unconfirmed action instead of stopping",
    "no_call": "No parsable tool call in the reply",
}


def describe() -> dict[str, str]:
    return dict(DEFINITIONS)
