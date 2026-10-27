"""Connect CSV processing to the shared single and batch prediction API."""
from __future__ import annotations

from collections.abc import Sequence

from . import api
from .predictors import EmotionPredictor, MockPredictor
from .schema import Prediction


class PredictorAdapter:
    """Use the same explicit predictor for single inputs and shared API batches.

    The shared API validates inputs and preserves batch order. Model failures
    propagate; this adapter never switches a supplied predictor to a mock.
    """

    def __init__(self, predictor: EmotionPredictor) -> None:
        self._predictor = predictor

    def predict(self, text: str) -> Prediction:
        return api.predict(text, predictor=self._predictor)

    def predict_batch(self, texts: Sequence[str]) -> list[Prediction]:
        return api.predict_batch(texts, predictor=self._predictor)


def create_mock_analyzer() -> PredictorAdapter:
    """Explicit development-only CLI factory; no model download or inference."""
    return PredictorAdapter(MockPredictor())


def create_mock_conversation_analyzer() -> MockPredictor:
    """Explicit conversation CLI factory exposing predict_conversation()."""
    return MockPredictor()
