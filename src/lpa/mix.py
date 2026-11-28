"""The code-switching condition.

Nobody writes formal Bangla to their phone. The bn-en condition is built
mechanically from the parallel rows: the Bangla sentence is kept as the frame,
and its content words (places, people, dates, numbers) are replaced by their
English surface forms. Building it by rule rather than by hand means the only
thing that changes between ``bn`` and ``bn-en`` is the script of the content
words, which is exactly the effect we want to isolate.
"""

from __future__ import annotations

import re

from .normalise import ALIASES, MONTHS, BN_DIGITS

_BN_MONTHS = {k: v for k, v in MONTHS.items() if any("\u0980" <= ch <= "\u09ff" for ch in k)}
_EN_MONTH = {v: k for k, v in MONTHS.items() if k.isascii()}
_BN_ALIASES = {k: v for k, v in ALIASES.items() if any("\u0980" <= ch <= "\u09ff" for ch in k)}


def to_english_digits(text: str) -> str:
    return text.translate({ord(BN_DIGITS[i]): str(i) for i in range(10)})


def code_switch(bn_intent: str) -> str:
    text = to_english_digits(bn_intent)
    for bn_month, number in sorted(_BN_MONTHS.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(bn_month, _EN_MONTH[number].capitalize())
    for bn_name, canonical in sorted(_BN_ALIASES.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(bn_name, canonical.title() if canonical.islower() else canonical)
    return re.sub(r"\s+", " ", text).strip()


def mixing_ratio(text: str) -> float:
    """Share of content tokens that are Latin script, as a sanity check on the mix."""
    tokens = re.findall(r"\w+", text)
    if not tokens:
        return 0.0
    return sum(1 for t in tokens if t.isascii()) / len(tokens)
