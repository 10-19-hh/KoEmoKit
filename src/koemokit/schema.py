"""Shared input/output types used across the project."""

from dataclasses import dataclass


# Project labels and IDs follow the existing taxonomy-v2 model contract.
EMOTION_LABELS = ("분노", "기쁨", "불안", "당황", "슬픔", "무기력")
LABEL_SET_VERSION = "remind-coarse-v2"
MAX_TURN_LENGTH = 2000


@dataclass(frozen=True)
class ConversationInput:
    """Two required utterances and an optional third, preserving raw text.

    CSV row IDs are intentionally owned by the CSV layer, not this model input.
    Blank optional turns are absent for display/inference but remain unchanged
    in hs03 so consumers can preserve their original records.
    """

    hs01: str
    hs02: str
    hs03: str | None = None

    def __post_init__(self) -> None:
        for name in ("hs01", "hs02", "hs03"):
            value = getattr(self, name)
            if name == "hs03" and value is None:
                continue
            if not isinstance(value, str):
                suffix = " or None" if name == "hs03" else ""
                raise TypeError(f"{name} must be a string{suffix}")
            if name != "hs03" and not value.strip():
                raise ValueError(f"{name} must not be empty or whitespace-only")
            if len(value) > MAX_TURN_LENGTH:
                raise ValueError(f"{name} must contain at most {MAX_TURN_LENGTH} characters")

    @property
    def turns(self) -> tuple[str, ...]:
        """Original utterances in order, excluding an absent optional turn."""
        required = (self.hs01, self.hs02)
        if self.hs03 is not None and self.hs03.strip():
            return required + (self.hs03,)
        return required

    @property
    def text(self) -> str:
        """Newline-joined display/echo text, not tokenizer preprocessing."""
        return "\n".join(self.turns)


@dataclass(frozen=True)
class Prediction:
    """A single emotion prediction."""

    text: str
    label: str
    confidence: float | None = None
    model_id: str = "unspecified"
    is_mock: bool = False
    label_set_version: str = LABEL_SET_VERSION

