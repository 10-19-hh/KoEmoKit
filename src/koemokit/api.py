"""Small Python API shared by the UI and CSV/CLI work."""

from collections.abc import Sequence

from .predictors import (
    ConversationPredictor, EmotionPredictor, MockPredictor,
    validate_conversation, validate_text,
)
from .schema import ConversationInput, Prediction

MAX_BATCH_SIZE = 256


def predict(text: str, *, predictor: EmotionPredictor | None = None) -> Prediction:
    """Predict one input; the default is explicitly a development mock."""
    validate_text(text)
    selected = predictor if predictor is not None else MockPredictor()
    return selected.predict(text)


def predict_batch(
    texts: Sequence[str], *, predictor: EmotionPredictor | None = None
) -> list[Prediction]:
    """Validate the full batch first and preserve order and duplicate rows.

    Empty input returns an empty list. Invalid input fails before calling the
    predictor. Inference exceptions propagate; no silent fallback is used.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings, such as a list")
    items = list(texts)
    if len(items) > MAX_BATCH_SIZE:
        raise ValueError(f"texts must contain at most {MAX_BATCH_SIZE} items")
    for index, text in enumerate(items):
        try:
            validate_text(text)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"texts[{index}]: {exc}") from exc
    selected = predictor if predictor is not None else MockPredictor()
    return [selected.predict(text) for text in items]


def predict_conversation(
    conversation: ConversationInput, *, predictor: ConversationPredictor | None = None
) -> Prediction:
    """Predict one structured conversation; default to an explicit mock result."""
    validate_conversation(conversation)
    selected = predictor if predictor is not None else MockPredictor()
    return selected.predict_conversation(conversation)


def predict_conversations(
    conversations: Sequence[ConversationInput], *, predictor: ConversationPredictor | None = None
) -> list[Prediction]:
    """Predict up to 256 conversations in order, keeping duplicate content.

    Validate all items before the first call. Empty input returns []. Backend
    errors propagate with no fallback or partial result. This shared batch API
    currently invokes the conversation adapter once per item.
    """
    if isinstance(conversations, (str, bytes)) or not isinstance(conversations, Sequence):
        raise TypeError("conversations must be a sequence of ConversationInput objects")
    items = list(conversations)
    if len(items) > MAX_BATCH_SIZE:
        raise ValueError(f"conversations must contain at most {MAX_BATCH_SIZE} items")
    for index, conversation in enumerate(items):
        try:
            validate_conversation(conversation)
        except TypeError as exc:
            raise TypeError(f"conversations[{index}]: {exc}") from exc
    selected = predictor if predictor is not None else MockPredictor()
    return [selected.predict_conversation(item) for item in items]
