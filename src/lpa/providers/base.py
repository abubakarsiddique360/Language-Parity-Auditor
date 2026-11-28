"""Provider interface: anything that turns a scenario into candidate replies."""

from __future__ import annotations

from dataclasses import dataclass

from ..schema import Scenario


@dataclass
class Sample:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Provider:
    name = "base"

    def generate(self, scenario: Scenario, n_samples: int = 1) -> list[Sample]:
        raise NotImplementedError
