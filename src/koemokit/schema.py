"""Shared input/output types used across the project."""

from dataclasses import dataclass


# Project labels and IDs follow the existing taxonomy-v2 model contract.
EMOTION_LABELS = ("분노", "기쁨", "불안", "당황", "슬픔", "무기력")
LABEL_SET_VERSION = "remind-coarse-v2"


@dataclass(frozen=True)
class Prediction:
    """A single emotion prediction."""

    text: str
    label: str
    confidence: float | None = None
    model_id: str = "unspecified"
    is_mock: bool = False
    label_set_version: str = LABEL_SET_VERSION

