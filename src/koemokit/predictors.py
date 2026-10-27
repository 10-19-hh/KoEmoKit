"""Replaceable prediction contract and dependency-free development mock."""

from hashlib import sha256
from typing import Protocol

from .schema import EMOTION_LABELS, Prediction

MAX_TEXT_LENGTH = 2000


def validate_text(text: str) -> str:
    """Validate without changing text so CSV rows retain their original input."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty or whitespace-only")
    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(f"text must contain at most {MAX_TEXT_LENGTH} characters")
    return text


class EmotionPredictor(Protocol):
    """Interface implemented by mock and future real-model adapters."""

    def predict(self, text: str) -> Prediction:
        """Return one prediction for one validated, non-empty string."""
        ...


class MockPredictor:
    """Stable synthetic labels for integration, never for model evaluation.

    SHA-256 selects a label independently of Python's randomized hash seed.
    A fixed label can be selected to exercise each UI state. Confidence is
    deliberately absent because no statistical model is being executed.
    """

    def __init__(self, *, fixed_label: str | None = None) -> None:
        if fixed_label is not None and fixed_label not in EMOTION_LABELS:
            raise ValueError(f"fixed_label must be one of {EMOTION_LABELS}")
        self._fixed_label = fixed_label

    def predict(self, text: str) -> Prediction:
        validate_text(text)
        digest = sha256(text.strip().encode("utf-8")).digest()
        label = self._fixed_label or EMOTION_LABELS[
            int.from_bytes(digest, byteorder="big") % len(EMOTION_LABELS)
        ]
        return Prediction(
            text=text,
            label=label,
            confidence=None,
            model_id="mock-v1",
            is_mock=True,
        )
