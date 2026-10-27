"""Shared input/output types used across the project."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prediction:
    """A single emotion prediction."""

    text: str
    label: str
    confidence: float | None = None

