"""Providers: mock, local Hugging Face, and the shared sample type."""

from .base import Provider, Sample
from .mock import NoisyMock, ScriptedMock

__all__ = ["Provider", "Sample", "ScriptedMock", "NoisyMock"]
