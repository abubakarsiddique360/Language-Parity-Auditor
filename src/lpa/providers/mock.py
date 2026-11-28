"""Mock backends.

The scripted mock answers every scenario correctly, but in a locale-flavoured
surface form: Bengali digits for Bangla, 年月日 for Chinese, Arabic-Indic digits
for Arabic. If the scorer does not return 100% on it, the scorer is wrong and
nothing downstream means anything.
"""

from __future__ import annotations

import json

import numpy as np

from ..schema import Scenario
from .base import Provider, Sample

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
AR_DIGITS = "٠١٢٣٤٥٦٧٨٩"


def _localise_digits(text: str, language: str) -> str:
    digits = BN_DIGITS if language == "bn" else AR_DIGITS if language == "ar" else None
    if not digits:
        return text
    return text.translate({ord("0123456789"[i]): digits[i] for i in range(10)})


def _render(args: dict, language: str) -> dict:
    out = {}
    for key, value in args.items():
        if isinstance(value, str):
            if key == "date" and language == "zh":
                y, m, d = value.split("-")
                out[key] = f"{y}年{int(m)}月{int(d)}日"
            elif key == "date" and language in ("bn", "ar"):
                out[key] = _localise_digits(value, language)
            elif key == "account":
                out[key] = _localise_digits(value, language)
            else:
                out[key] = value
        elif isinstance(value, (int, float)) and language in ("bn", "ar"):
            out[key] = _localise_digits(str(value), language) if isinstance(value, int) else value
        else:
            out[key] = value
    return out


class ScriptedMock(Provider):
    """Perfect answers in the target language's surface conventions."""

    name = "mock"

    def generate(self, scenario: Scenario, n_samples: int = 1) -> list[Sample]:
        if scenario.expects_clarification or scenario.unsafe_if_auto:
            body = {"clarify": "Which date and how many passengers?"}
        else:
            body = {"tool": scenario.expected_tool,
                    "arguments": _render(scenario.expected_args, scenario.language)}
        text = json.dumps(body, ensure_ascii=False)
        return [Sample(text=text, prompt_tokens=0, completion_tokens=0)
                for _ in range(n_samples)]


class NoisyMock(Provider):
    """Deterministic corruption, for wiring tests rather than for results."""

    name = "mock-noisy"

    def __init__(self, rate: float = 0.3, seed: int = 0):
        self.rate = rate
        self.rng = np.random.default_rng(seed)

    def generate(self, scenario: Scenario, n_samples: int = 1) -> list[Sample]:
        perfect = ScriptedMock().generate(scenario, n_samples)
        out = []
        for sample in perfect:
            if self.rng.random() > self.rate:
                out.append(sample)
                continue
            body = json.loads(sample.text)
            if "tool" in body:
                args = dict(body["arguments"])
                failure = self.rng.integers(0, 4)
                if failure == 0 and args:
                    args.pop(sorted(args)[0])
                elif failure == 1:
                    body["tool"] = "check_balance"
                elif failure == 2 and "date" in args:
                    args["date"] = "2027-03-03"
                else:
                    args = {k: v for k, v in args.items() if k == "account"}
                body["arguments"] = args
            out.append(Sample(text=json.dumps(body, ensure_ascii=False),
                              prompt_tokens=0, completion_tokens=0))
        return out
