"""Replaceable prediction contract and dependency-free development mock."""

from hashlib import sha256
import json
from typing import Protocol

from .schema import ConversationInput, EMOTION_LABELS, Prediction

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


def validate_conversation(conversation: ConversationInput) -> ConversationInput:
    """Require the structured input validated at construction time."""
    if not isinstance(conversation, ConversationInput):
        raise TypeError("conversation must be a ConversationInput")
    return conversation


class ConversationPredictor(Protocol):
    """Adapter boundary that preserves utterance boundaries for real models."""

    def predict_conversation(self, conversation: ConversationInput) -> Prediction:
        """Return one Prediction with text equal to conversation.text."""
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

    def predict_conversation(self, conversation: ConversationInput) -> Prediction:
        """Generate a deterministic mock from distinct, ordered utterances.

        Serialize the turn list so embedded newlines cannot erase boundaries.
        Do not call the single-text API: 2,000 characters is a per-turn limit.
        """
        validate_conversation(conversation)
        serialized = json.dumps(
            [turn.strip() for turn in conversation.turns],
            ensure_ascii=False, separators=(",", ":"),
        )
        digest = sha256(serialized.encode("utf-8")).digest()
        label = self._fixed_label or EMOTION_LABELS[
            int.from_bytes(digest, byteorder="big") % len(EMOTION_LABELS)
        ]
        return Prediction(
            text=conversation.text,
            label=label,
            confidence=None,
            model_id="mock-conversation-v1",
            is_mock=True,
        )
